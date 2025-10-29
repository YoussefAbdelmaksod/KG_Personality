"""
Knowledge Graph Extractor for Synthetic Data
============================================

Extracts knowledge graphs from synthetic text documents and predicts personality traits.

Design Rationale (LLM-Guided):
- Multi-stage pipeline: linguistic features → entities → relationships → personality
- Chain-of-thought prompting for better reasoning
- Few-shot learning with examples
- Confidence scoring for predictions
"""

import os
import json
import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import google.generativeai as genai
from cache_utils import cache_api_response

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('kg_extractor.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """Extracted entity"""
    name: str
    type: str
    confidence: float = 1.0
    
    def to_dict(self):
        return asdict(self)


@dataclass
class Relationship:
    """Extracted relationship"""
    source: str
    target: str
    relation: str
    confidence: float = 1.0
    
    def to_dict(self):
        return asdict(self)


@dataclass
class PersonalityPrediction:
    """Predicted personality profile"""
    openness: float
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float
    confidence: float
    evidence: List[str]
    
    def to_dict(self):
        return asdict(self)


class KnowledgeGraphExtractor:
    """
    Extracts knowledge graphs from text using LLM
    
    Pipeline:
    1. Extract linguistic features
    2. Extract entities with chain-of-thought
    3. Extract relationships with few-shot examples
    4. Predict personality from text analysis
    """
    
    def __init__(self, api_key: str = None):
        """Initialize with Gemini API"""
        self.api_key = api_key or os.getenv('GOOGLE_API_KEY')
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not found")
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash')
        print("✓ Initialized Knowledge Graph Extractor with Gemini 2.0 Flash")
    
    def extract_linguistic_features(self, text: str) -> Dict[str, Any]:
        """
        Extract basic linguistic features from text
        
        Features:
        - Word count, sentence count
        - Pronoun usage (I, we, you, they)
        - Sentiment indicators
        - Question/exclamation marks
        """
        words = text.split()
        sentences = text.split('.')
        
        # Count pronouns (simple approach)
        first_person = text.lower().count(' i ') + text.lower().count(' me ') + text.lower().count(' my ')
        we_count = text.lower().count(' we ') + text.lower().count(' us ') + text.lower().count(' our ')
        you_count = text.lower().count(' you ') + text.lower().count(' your ')
        
        return {
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_word_length': sum(len(w) for w in words) / max(len(words), 1),
            'first_person_count': first_person,
            'we_count': we_count,
            'you_count': you_count,
            'question_count': text.count('?'),
            'exclamation_count': text.count('!')
        }
    
    @cache_api_response(ttl=3600)  # Cache for 1 hour
    def extract_entities_with_cot(self, text: str) -> List[Entity]:
        """
        Extract entities using chain-of-thought prompting
        
        Chain-of-thought improves accuracy by making the LLM explain its reasoning
        """
        logger.info("Extracting entities with chain-of-thought prompting")
        prompt = f"""Extract entities from the text using step-by-step reasoning.

TEXT:
{text}

INSTRUCTIONS:
Let's think step by step:
1. First, identify all named entities (people, places, organizations)
2. Then, identify important concepts and events
3. Finally, classify each entity by type

Return a JSON array with this EXACT format:
[
  {{"name": "Entity Name", "type": "PERSON|ORG|LOC|CONCEPT|EVENT", "confidence": 0.95}},
  ...
]

Return ONLY the JSON array, no explanations."""

        try:
            response = self.model.generate_content(prompt)
            json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if json_match:
                entities_data = json.loads(json_match.group())
                return [Entity(**e) for e in entities_data]
            return []
        except Exception as e:
            logger.error(f"Entity extraction failed: {str(e)}", exc_info=True)
            return []
    
    @cache_api_response(ttl=3600)  # Cache for 1 hour
    def extract_relationships_with_fewshot(self, text: str, 
                                           entities: List[Entity]) -> List[Relationship]:
        """
        Extract relationships using few-shot learning
        
        Few-shot examples guide the LLM to produce better outputs
        """
        logger.info("Extracting relationships with few-shot learning")
        if not entities:
            return []
        
        entity_names = [e.name for e in entities]
        
        # Few-shot examples
        examples = """
EXAMPLE 1:
Text: "John works at Google in California."
Entities: John, Google, California
Relationships:
[
  {"source": "John", "target": "Google", "relation": "works_at", "confidence": 0.95},
  {"source": "Google", "target": "California", "relation": "located_in", "confidence": 0.90}
]

EXAMPLE 2:
Text: "Sarah founded TechCorp and leads the AI team."
Entities: Sarah, TechCorp, AI team
Relationships:
[
  {"source": "Sarah", "target": "TechCorp", "relation": "founded", "confidence": 0.95},
  {"source": "Sarah", "target": "AI team", "relation": "leads", "confidence": 0.90}
]
"""
        
        prompt = f"""{examples}

Now extract relationships from this text:

TEXT:
{text}

ENTITIES: {', '.join(entity_names)}

Return a JSON array with this EXACT format:
[
  {{"source": "Entity1", "target": "Entity2", "relation": "relation_type", "confidence": 0.95}},
  ...
]

Rules:
- source and target MUST be from the entity list
- Use clear relation names (works_at, founded, located_in, etc.)
- Include confidence score (0-1)

Return ONLY the JSON array."""

        try:
            response = self.model.generate_content(prompt)
            json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if json_match:
                rels_data = json.loads(json_match.group())
                # Filter to valid entities
                valid_rels = []
                for r in rels_data:
                    if r['source'] in entity_names and r['target'] in entity_names:
                        valid_rels.append(Relationship(**r))
                return valid_rels
            return []
        except Exception as e:
            logger.error(f"Relationship extraction failed: {str(e)}", exc_info=True)
            return []
    
    @cache_api_response(ttl=3600)  # Cache for 1 hour
    def predict_personality(self, text: str, 
                           linguistic_features: Dict[str, Any]) -> PersonalityPrediction:
        """
        Predict Big Five personality traits from text
        
        Uses linguistic features + text analysis
        """
        logger.info("Predicting personality traits")
        prompt = f"""Analyze this text and predict Big Five personality traits.

TEXT:
{text}

LINGUISTIC FEATURES:
{json.dumps(linguistic_features, indent=2)}

PERSONALITY TRAITS (0-1 scale):
- Openness: Creativity, curiosity, intellectual engagement
- Conscientiousness: Organization, planning, attention to detail
- Extraversion: Social engagement, enthusiasm, expressiveness
- Agreeableness: Cooperation, empathy, politeness
- Neuroticism: Emotional volatility, anxiety, negative affect

ANALYSIS GUIDELINES:
- High first-person count → High Neuroticism (self-focus)
- Many questions → High Neuroticism (anxiety, doubt)
- "We" pronouns → High Extraversion (social)
- Complex vocabulary → High Openness
- Organized structure → High Conscientiousness
- Positive sentiment → Low Neuroticism, High Agreeableness

Return a JSON object with this EXACT format:
{{
  "openness": 0.0-1.0,
  "conscientiousness": 0.0-1.0,
  "extraversion": 0.0-1.0,
  "agreeableness": 0.0-1.0,
  "neuroticism": 0.0-1.0,
  "confidence": 0.0-1.0,
  "evidence": ["reason 1", "reason 2", ...]
}}

Return ONLY the JSON object."""

        try:
            response = self.model.generate_content(prompt)
            json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
            if json_match:
                pred_data = json.loads(json_match.group())
                return PersonalityPrediction(**pred_data)
            # Fallback
            return PersonalityPrediction(0.5, 0.5, 0.5, 0.5, 0.5, 0.3, ["Parse error"])
        except Exception as e:
            logger.error(f"Personality prediction failed: {str(e)}", exc_info=True)
            return PersonalityPrediction(0.5, 0.5, 0.5, 0.5, 0.5, 0.3, ["Error"])
    
    def extract_knowledge_graph(self, text: str, doc_id: str = "unknown") -> Dict[str, Any]:
        """
        Extract complete knowledge graph from text
        
        Returns:
        - entities: List of extracted entities
        - relationships: List of extracted relationships
        - personality: Predicted personality profile
        - linguistic_features: Extracted features
        """
        print(f"\n{'='*60}")
        print(f"Extracting Knowledge Graph: {doc_id}")
        print(f"{'='*60}")
        
        # Stage 1: Linguistic features
        print("[1/4] Extracting linguistic features...")
        features = self.extract_linguistic_features(text)
        print(f"  → {features['word_count']} words, {features['sentence_count']} sentences")
        
        # Stage 2: Entities (with chain-of-thought)
        print("[2/4] Extracting entities (chain-of-thought)...")
        entities = self.extract_entities_with_cot(text)
        print(f"  → Found {len(entities)} entities")
        
        # Stage 3: Relationships (with few-shot)
        print("[3/4] Extracting relationships (few-shot)...")
        relationships = self.extract_relationships_with_fewshot(text, entities)
        print(f"  → Found {len(relationships)} relationships")
        
        # Stage 4: Personality prediction
        print("[4/4] Predicting personality...")
        personality = self.predict_personality(text, features)
        print(f"  → Confidence: {personality.confidence:.2f}")
        
        kg = {
            'doc_id': doc_id,
            'entities': [e.to_dict() for e in entities],
            'relationships': [r.to_dict() for r in relationships],
            'personality': personality.to_dict(),
            'linguistic_features': features,
            'text_length': len(text)
        }
        
        print(f"✓ Knowledge graph extraction complete!")
        print(f"{'='*60}\n")
        
        return kg


# Example usage
if __name__ == "__main__":
    # Check for API key
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("⚠ ERROR: GOOGLE_API_KEY not found!")
        print("Set it with: export GOOGLE_API_KEY='your-key-here'")
        exit(1)
    
    # Initialize extractor
    extractor = KnowledgeGraphExtractor(api_key)
    
    # Sample text
    sample_text = """
    I've been working at TechCorp for three years now, and I absolutely love it. 
    My manager, Sarah, is incredibly supportive and always encourages creative thinking. 
    We're developing an AI system that could revolutionize healthcare. The team meets 
    every week in San Francisco to discuss new ideas. I'm particularly excited about 
    the machine learning component that I'm leading. Sometimes I worry about whether 
    we'll meet our deadlines, but the collaborative environment keeps me motivated.
    """
    
    # Extract knowledge graph
    kg = extractor.extract_knowledge_graph(sample_text, doc_id="sample_001")
    
    # Display results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    
    print(f"\nEntities ({len(kg['entities'])}):")
    for entity in kg['entities']:
        print(f"  - {entity['name']} ({entity['type']}) [conf: {entity['confidence']:.2f}]")
    
    print(f"\nRelationships ({len(kg['relationships'])}):")
    for rel in kg['relationships']:
        print(f"  - {rel['source']} --[{rel['relation']}]--> {rel['target']} [conf: {rel['confidence']:.2f}]")
    
    print(f"\nPersonality Profile:")
    p = kg['personality']
    print(f"  Openness: {p['openness']:.2f}")
    print(f"  Conscientiousness: {p['conscientiousness']:.2f}")
    print(f"  Extraversion: {p['extraversion']:.2f}")
    print(f"  Agreeableness: {p['agreeableness']:.2f}")
    print(f"  Neuroticism: {p['neuroticism']:.2f}")
    print(f"  Confidence: {p['confidence']:.2f}")
    
    print(f"\nEvidence:")
    for evidence in p['evidence'][:3]:
        print(f"  - {evidence}")
