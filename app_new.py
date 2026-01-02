from flask import Flask, request, render_template, jsonify, send_file, session
import subprocess
import json
import os
from pathlib import Path
import uuid
from chapter_mapping import get_all_chapters, get_chapter_info

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this in production

# Global storage for generation progress
generation_progress = {}

@app.route("/")
def index():
    chapters = get_all_chapters()
    return render_template("index_new.html", chapters=chapters)

@app.route("/generate", methods=["POST"])
def generate_questions():
    try:
        data = request.get_json()
        selected_chapters = data.get('chapters', [])
        section_counts = data.get('section_counts', {})
        
        if not selected_chapters:
            return jsonify({"error": "Please select at least one chapter"}), 400
        
        if not any(count > 0 for count in section_counts.values()):
            return jsonify({"error": "Please specify at least one question"}), 400
        
        # Generate unique job ID
        job_id = str(uuid.uuid4())
        session['current_job'] = job_id
        
        # Initialize progress tracking
        total_questions = sum(section_counts.values())
        generation_progress[job_id] = {
            "status": "starting",
            "progress": 0,
            "total": total_questions,
            "current_section": "",
            "questions_generated": 0,
            "error": None
        }
        
        # Create custom blueprint based on user selection
        custom_blueprint = create_custom_blueprint(section_counts)
        blueprint_path = f"temp_blueprint_{job_id}.json"
        
        with open(blueprint_path, 'w') as f:
            json.dump(custom_blueprint, f, indent=2)
        
        # Start generation in background (we'll simulate this for now)
        # In a real implementation, you'd use celery or threading
        try:
            output_path = f"generated_paper/paper_{job_id}.html"
            
            # Build command
            venv_python = r"C:\Users\Student\rag311\Scripts\python.exe"


            cmd = [
                venv_python, "paper_generator.py",
                "--format", "html", 
                "--include-answers",
                "--output", output_path,
                "--blueprint", blueprint_path,
                "--model", "mistral"
            ]

            
            if selected_chapters:
                cmd.extend(["--units", ",".join(selected_chapters)])
            
            # Update progress
            generation_progress[job_id]["status"] = "generating"
            
            # Run the generation with appropriate timeout for mistral
            # result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # 10 minutes
            # Inside app.py

            # Change the timeout value here
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800) # 30 minutes
            print("\n🔥 Subprocess STDOUT:")
            print(result.stdout)

            print("\n💥 Subprocess STDERR:")
            print(result.stderr)
            
            # Clean up temp blueprint
            if os.path.exists(blueprint_path):
                os.remove(blueprint_path)
            
            if result.returncode == 0:
                generation_progress[job_id]["status"] = "completed"
                generation_progress[job_id]["progress"] = 100
                generation_progress[job_id]["output_file"] = output_path
                return jsonify({
                    "success": True, 
                    "job_id": job_id,
                    "message": "Question paper generated successfully!",
                    "download_url": f"/download/{job_id}"
                })
            else:
                generation_progress[job_id]["status"] = "error"
                generation_progress[job_id]["error"] = result.stderr
                return jsonify({"error": f"Generation failed: {result.stderr}"}), 500
                
        except subprocess.TimeoutExpired:
            generation_progress[job_id]["status"] = "error" 
            generation_progress[job_id]["error"] = "Generation timed out after 10 minutes. This usually indicates the model is taking too long or there's an issue with the Ollama service."
            return jsonify({"error": "Generation timed out after 10 minutes. Please check if Ollama is running and try with fewer questions."}), 500
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/progress/<job_id>")
def get_progress(job_id):
    """Get generation progress for a job"""
    if job_id not in generation_progress:
        return jsonify({"error": "Job not found"}), 404
    
    return jsonify(generation_progress[job_id])

@app.route("/download/<job_id>")
def download_paper(job_id):
    """Download generated paper"""
    if job_id not in generation_progress:
        return "Job not found", 404
    
    job_info = generation_progress[job_id]
    if job_info["status"] != "completed":
        return "Paper not ready", 404
    
    output_file = job_info.get("output_file")
    if not output_file or not os.path.exists(output_file):
        return "File not found", 404
    
    return send_file(output_file, as_attachment=True, download_name=f"cbse_science_paper_{job_id}.html")

def create_custom_blueprint(section_counts):
    """Create a custom blueprint based on user selection"""
    sections = []
    
    if section_counts.get("mcq", 0) > 0:
        sections.append({
            "name": "Section A",
            "type": "objective", 
            "marks_per_question": 1,
            "count": section_counts["mcq"],
            "description": "Multiple Choice Questions (MCQ)"
        })
    
    if section_counts.get("very_short", 0) > 0:
        sections.append({
            "name": "Section B",
            "type": "very_short_answer",
            "marks_per_question": 2, 
            "count": section_counts["very_short"],
            "description": "Very Short Answer Questions"
        })
    
    if section_counts.get("short", 0) > 0:
        sections.append({
            "name": "Section C", 
            "type": "short_answer",
            "marks_per_question": 3,
            "count": section_counts["short"], 
            "description": "Short Answer Questions"
        })
    
    if section_counts.get("long", 0) > 0:
        sections.append({
            "name": "Section D",
            "type": "long_answer", 
            "marks_per_question": 5,
            "count": section_counts["long"],
            "description": "Long Answer Questions"
        })
    
    total_marks = sum(s["marks_per_question"] * s["count"] for s in sections)
    
    return {
        "title": "CBSE Class 10 Science - Custom Question Paper",
        "total_marks": total_marks,
        "sections": sections
    }

if __name__ == "__main__":
    # Ensure directories exist
    os.makedirs("generated_paper", exist_ok=True)
    app.run(debug=True, host='127.0.0.1', port=5000)
