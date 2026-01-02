import argparse
import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader  # New import
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
from get_embedding_function import get_embedding_function
from langchain_community.vectorstores import Chroma  # New import
import fitz  # PyMuPDF
from PIL import Image
import io
from PIL import ImageDraw
import json


CHROMA_PATH = "chroma"
DATA_PATH = "data"
IMAGE_DIR = os.path.join(DATA_PATH, "images")


def extract_images_and_captions(data_path: str):
    """Extract images from PDFs under data_path and optionally caption them.
    If a page contains no embedded images, render the page, mask text blocks
    (to avoid leaking answers) and save the masked page image as a fallback.
    Returns a dict mapping 'filename:page' -> list of image file paths and captions dict.
    """
    os.makedirs(IMAGE_DIR, exist_ok=True)

    images_by_page = {}  # key: 'source:page' -> list of image paths
    captions_by_image = {}  # image path -> caption

    # Attempt to import transformers captioner; if unavailable, skip captions.
    try:
        from transformers import pipeline
        caption_pipeline = None
        try:
            # prefer GPU if available (device=0)
            caption_pipeline = pipeline("image-captioning", model="Salesforce/blip-image-captioning-base", device=0)
        except Exception:
            try:
                caption_pipeline = pipeline("image-captioning", model="Salesforce/blip-image-captioning-base")
            except Exception:
                caption_pipeline = None
    except Exception:
        caption_pipeline = None

    zoom = 2  # render scale for better resolution
    mat = fitz.Matrix(zoom, zoom)

    for fname in os.listdir(data_path):
        if not fname.lower().endswith('.pdf'):
            continue
        pdf_path = os.path.join(data_path, fname)
        doc = fitz.open(pdf_path)
        base_name = os.path.splitext(fname)[0]
        for page_index in range(len(doc)):
            page = doc[page_index]
            image_list = page.get_images(full=True)
            key = f"{pdf_path}:{page_index+1}"
            images_by_page.setdefault(key, [])

            if image_list:
                # save embedded images as before
                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    try:
                        pix = fitz.Pixmap(doc, xref)
                        if pix.n >= 5:  # CMYK or with alpha, convert
                            pix = fitz.Pixmap(fitz.csRGB, pix)
                        out_name = f"{base_name}_p{page_index+1}_{img_index+1}.png"
                        out_path = os.path.join(IMAGE_DIR, out_name)
                        pix.save(out_path)
                        images_by_page[key].append(out_path)

                        # caption (best-effort)
                        if caption_pipeline:
                            try:
                                caption = caption_pipeline(out_path)[0]['generated_text']
                                captions_by_image[out_path] = caption
                            except Exception:
                                captions_by_image[out_path] = None
                    except Exception:
                        # skip problematic images
                        continue
            else:
                # Fallback: render page and mask text bounding boxes so diagrams remain
                try:
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    img_data = pix.tobytes("png")
                    pil = Image.open(io.BytesIO(img_data)).convert("RGB")
                    draw = ImageDraw.Draw(pil)

                    # mask text blocks using page.get_text('blocks') coordinates
                    try:
                        blocks = page.get_text("blocks")
                        for b in blocks:
                            x0, y0, x1, y1 = b[:4]
                            draw.rectangle([x0 * zoom, y0 * zoom, x1 * zoom, y1 * zoom], fill=(255, 255, 255))
                    except Exception:
                        # if we can't get blocks, continue with unmasked page
                        pass

                    out_name = f"{base_name}_p{page_index+1}_masked.png"
                    out_path = os.path.join(IMAGE_DIR, out_name)
                    pil.save(out_path, format="PNG")
                    images_by_page[key].append(out_path)

                    if caption_pipeline:
                        try:
                            caption = caption_pipeline(out_path)[0]['generated_text']
                            captions_by_image[out_path] = caption
                        except Exception:
                            captions_by_image[out_path] = None
                except Exception:
                    # if rendering fails, skip
                    continue

    return images_by_page, captions_by_image


def main():

    # Check if the database should be cleared (using the --clear flag).
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    parser.add_argument("--rebuild", action="store_true", help="Clear and rebuild the Chroma DB with specified chunking.")
    parser.add_argument("--chunk-size", type=int, default=1200, help="Chunk size for text splitting (default 1200)")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap for text splitting (default 200)")
    args = parser.parse_args()

    if args.reset:
        print("✨ Clearing Database")
        clear_database()

    # If rebuild requested, clear DB first
    if args.rebuild:
        print("✨ Rebuilding Database with chunk_size=%s overlap=%s" % (args.chunk_size, args.chunk_overlap))
        clear_database()

    # Extract images and captions first (best-effort).
    try:
        images_by_page, captions_by_image = extract_images_and_captions(DATA_PATH)
    except Exception:
        images_by_page, captions_by_image = {}, {}

    # Create (or update) the data store.
    documents = load_documents()
    chunks = split_documents(documents, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    # Attach images/captions to chunk metadata before adding to Chroma
    for chunk in chunks:
        source = chunk.metadata.get('source')
        page = chunk.metadata.get('page')
        if source and page:
            page_key = f"{source}:{page}"
            imgs = images_by_page.get(page_key) or []
            if imgs:
                # Chroma metadata values must be primitives; serialize lists to JSON strings
                chunk.metadata['images'] = json.dumps(imgs)
                # add captions list aligned to imgs
                chunk.metadata['image_captions'] = json.dumps([captions_by_image.get(p) for p in imgs])

    add_to_chroma(chunks)


def load_documents():
    document_loader = PyPDFDirectoryLoader(DATA_PATH)
    return document_loader.load()


def split_documents(documents: list[Document], chunk_size: int = 1200, chunk_overlap: int = 200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    return text_splitter.split_documents(documents)


def add_to_chroma(chunks: list[Document]):
    # Load the existing database.
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )

    # Calculate Page IDs.
    chunks_with_ids = calculate_chunk_ids(chunks)

    # Add or Update the documents.
    existing_items = db.get(include=[])  # IDs are always included by default
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Only add documents that don't exist in the DB.
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f"👉 Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
        db.persist()
    else:
        print("✅ No new documents to add")


def calculate_chunk_ids(chunks):

    # This will create IDs like "data/jesc101.pdf:6:2"
    # Page Source : Page Number : Chunk Index

    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get('source')
        page = chunk.metadata.get('page')
        current_page_id = f"{source}:{page}"

        # If the page ID is the same as the last one, increment the index.
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        # Calculate the chunk ID.
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        # Add it to the page meta-data.
        chunk.metadata['id'] = chunk_id

        # Add `unit` metadata derived from the filename (e.g., 'chapter1.pdf' -> 'chapter1').
        # This lets us filter/retrieve chunks by unit later when generating papers.
        try:
            import os

            filename = os.path.basename(source) if source else None
            unit_name = os.path.splitext(filename)[0] if filename else None
            chunk.metadata['unit'] = unit_name
        except Exception:
            # If anything goes wrong, leave `unit` unset.
            pass

    return chunks


def clear_database():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)


if __name__ == "__main__":
    main()
