# Chapter mapping for CBSE Class 10 Science

CHAPTER_MAPPING = {
    "jesc101": {
        "unit": "Unit I: Chemical Substances - Nature and Behaviour",
        "chapter": "Chapter 1: Chemical Reactions and Equations",
        "topics": [
            "Chemical equation", "Balanced chemical equation", "Implications of a balanced chemical equation", 
            "Types of chemical reactions", "Combination reactions", "Decomposition reactions", 
            "Displacement reactions", "Double displacement reactions", "Precipitation reactions", 
            "Endothermic reactions", "Exothermic reactions", "Oxidation and reduction"
        ]
    },
    "jesc102": {
        "unit": "Unit I: Chemical Substances - Nature and Behaviour", 
        "chapter": "Chapter 2: Acids, Bases and Salts",
        "topics": [
            "Definitions in terms of H+ and OH- ions", "General properties of acids and bases", 
            "Examples and uses", "Concept of pH scale", "Importance of pH in everyday life", 
            "Preparation and uses of Sodium Hydroxide", "Bleaching powder", "Baking soda", 
            "Washing soda", "Plaster of Paris"
        ]
    },
    "jesc103": {
        "unit": "Unit I: Chemical Substances - Nature and Behaviour",
        "chapter": "Chapter 3: Metals and Non-metals", 
        "topics": [
            "Properties of metals and non-metals", "Reactivity series", "Formation and properties of ionic compounds", 
            "Basic metallurgical processes", "Corrosion and its prevention"
        ]
    },
    "jesc104": {
        "unit": "Unit I: Chemical Substances - Nature and Behaviour",
        "chapter": "Chapter 4: Carbon Compounds",
        "topics": [
            "Covalent bonding in carbon compounds", "Versatile nature of carbon", "Homologous series",
            "Nomenclature of carbon compounds containing functional groups", "Halogens", "Alcohol", 
            "Ketones", "Aldehydes", "Alkanes and alkynes", "Saturated hydrocarbons", 
            "Unsaturated hydrocarbons", "Chemical properties of carbon compounds", "Combustion", 
            "Oxidation", "Addition and substitution reaction", "Ethanol and Ethanoic acid", 
            "Properties and uses", "Soaps and detergents"
        ]
    },
    "jesc105": {
        "unit": "Unit II: World of Living",
        "chapter": "Chapter 5: Life Processes", 
        "topics": [
            "Living Being", "Basic concept of nutrition", "Respiration", "Transport in plants and animals", 
            "Excretion in plants and animals"
        ]
    },
    "jesc106": {
        "unit": "Unit II: World of Living",
        "chapter": "Chapter 6: Control and Co-ordination in Animals and Plants",
        "topics": [
            "Tropic movements in plants", "Introduction of plant hormones", "Control and coordination in animals", 
            "Nervous system", "Voluntary, involuntary, and reflex action", "Chemical coordination", "Animal hormones"
        ]
    },
    "jesc107": {
        "unit": "Unit II: World of Living", 
        "chapter": "Chapter 7: Reproduction",
        "topics": [
            "Reproduction in animals and plants", "Asexual and sexual reproduction", "Reproductive health", 
            "Need and methods of family planning", "Safe sex vs HIV/AIDS", "Childbearing and women's health"
        ]
    },
    "jesc108": {
        "unit": "Unit II: World of Living",
        "chapter": "Chapter 8: Heredity and Evolution", 
        "topics": [
            "Heredity", "Mendel's contribution", "Laws for inheritance of traits", "Sex determination", 
            "Brief introduction"
        ]
    },
    "jesc109": {
        "unit": "Unit III: Natural Phenomena",
        "chapter": "Chapter 9: Light - Reflection and Refraction",
        "topics": [
            "Reflection of light by curved surfaces", "Images formed by spherical mirrors", 
            "Centre of curvature", "Principal axis", "Principal focus", "Focal length", 
            "Mirror formula", "Magnification", "Refraction", "Laws of refraction", "Refractive index", 
            "Refraction of light by spherical lens", "Image formed by spherical lenses", 
            "Lens formula", "Power of a lens"
        ]
    },
    "jesc110": {
        "unit": "Unit III: Natural Phenomena",
        "chapter": "Chapter 10: Human Eye and Colourful World",
        "topics": [
            "Functioning of a lens in the human eye", "Defects of vision and their corrections", 
            "Applications of spherical mirrors and lenses", "Refraction of light through a prism", 
            "Dispersion of light", "Scattering of light", "Applications in daily life"
        ]
    },
    "jesc111": {
        "unit": "Unit IV: Effects of Current",
        "chapter": "Chapter 11: Electricity", 
        "topics": [
            "Electric current", "Potential difference", "Ohm's law", "Resistance", "Resistivity", 
            "Factors on which the resistance of a conductor depends", "Series combination of resistors", 
            "Parallel combination of resistors", "Applications in daily life", "Heating effect of electric current", 
            "Electric power", "Interrelation between P, V, I and R"
        ]
    },
    "jesc112": {
        "unit": "Unit IV: Effects of Current",
        "chapter": "Chapter 12: Magnetic Effects of Current",
        "topics": [
            "Magnetic field", "Field lines", "Field due to a current carrying conductor", 
            "Field due to current carrying coil or solenoid", "Force on current carrying conductor", 
            "Fleming's Left Hand Rule", "Direct current", "Alternating current", "Frequency of AC", 
            "Advantage of AC over DC", "Domestic electric circuits"
        ]
    },
    "jesc113": {
        "unit": "Unit V: Natural Resources",
        "chapter": "Chapter 13: Our Environment",
        "topics": [
            "Eco-system", "Environmental problems", "Ozone depletion", "Waste production and their solutions", 
            "Biodegradable and non-biodegradable substances"
        ]
    }
}

def get_chapter_info(pdf_name):
    """Get chapter information for a given PDF name"""
    return CHAPTER_MAPPING.get(pdf_name, {
        "unit": "Unknown Unit",
        "chapter": "Unknown Chapter", 
        "topics": ["General Science"]
    })

def get_all_chapters():
    """Get all chapter information for web interface"""
    chapters = []
    for pdf_name, info in CHAPTER_MAPPING.items():
        chapters.append({
            'pdf_name': pdf_name,
            'chapter': info['chapter'],
            'unit': info['unit']
        })
    return chapters

def get_chapters_by_unit():
    """Get chapters organized by unit"""
    units = {}
    for pdf_name, info in CHAPTER_MAPPING.items():
        unit = info['unit']
        if unit not in units:
            units[unit] = []
        units[unit].append({
            'pdf_name': pdf_name,
            'chapter': info['chapter']
        })
    return units

def get_all_topics():
    """Get all topics from all chapters"""
    all_topics = []
    for pdf_name, info in CHAPTER_MAPPING.items():
        for topic in info['topics']:
            all_topics.append({
                'topic': topic,
                'chapter': info['chapter'],
                'pdf_name': pdf_name
            })
    return all_topics

def get_units():
    """Get all unit names"""
    units = set()
    for info in CHAPTER_MAPPING.values():
        units.add(info['unit'])
    return list(units)
