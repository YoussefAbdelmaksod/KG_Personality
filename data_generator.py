"""
Synthetic Data Generator for Knowledge Graph Construction
==========================================================

Generates synthetic text documents with embedded personality traits
for testing the knowledge graph extraction system.

Design Rationale (LLM-Guided):
- Generate diverse text samples with varying personality profiles
- Embed entities, relationships, and personality markers in text
- Create ground truth labels for evaluation
- Ensure realistic linguistic patterns
"""

import os
import json
import random
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import google.generativeai as genai


@dataclass
class PersonalityProfile:
    """Big Five personality traits (0-1 scale)"""
    openness: float
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float
    
    def to_dict(self):
        return asdict(self)


@dataclass
class SyntheticDocument:
    """A synthetic text document with ground truth"""
    doc_id: str
    text: str
    personality: PersonalityProfile
    entities: List[Dict[str, str]]
    relationships: List[Dict[str, str]]
    metadata: Dict[str, Any]
    
    def to_dict(self):
        return {
            'doc_id': self.doc_id,
            'text': self.text,
            'personality': self.personality.to_dict(),
            'entities': self.entities,
            'relationships': self.relationships,
            'metadata': self.metadata
        }


class SyntheticDataGenerator:
    """
    Generates synthetic documents using LLM
    
    Strategy:
    1. Define personality profiles
    2. Generate text that exhibits those traits
    3. Embed entities and relationships
    4. Create ground truth labels
    """
    
    def __init__(self, api_key: str = None):
        """Initialize with Gemini API"""
        self.api_key = api_key or os.getenv('GOOGLE_API_KEY')
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not found")
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash')
        print("✓ Initialized Synthetic Data Generator with Gemini 2.0 Flash")
    
    def generate_personality_profile(self, profile_type: str = "random") -> PersonalityProfile:
        """
        Generate a personality profile
        
        Profile types:
        - random: Random values
        - extreme_high: High on all traits
        - extreme_low: Low on all traits
        - mixed: Varied traits
        """
        if profile_type == "random":
            return PersonalityProfile(
                openness=random.uniform(0.2, 0.9),
                conscientiousness=random.uniform(0.2, 0.9),
                extraversion=random.uniform(0.2, 0.9),
                agreeableness=random.uniform(0.2, 0.9),
                neuroticism=random.uniform(0.2, 0.9)
            )
        elif profile_type == "extreme_high":
            return PersonalityProfile(0.9, 0.9, 0.9, 0.9, 0.1)
        elif profile_type == "extreme_low":
            return PersonalityProfile(0.1, 0.1, 0.1, 0.1, 0.9)
        else:  # mixed
            return PersonalityProfile(
                openness=random.choice([0.2, 0.8]),
                conscientiousness=random.choice([0.2, 0.8]),
                extraversion=random.choice([0.2, 0.8]),
                agreeableness=random.choice([0.2, 0.8]),
                neuroticism=random.choice([0.2, 0.8])
            )
    
    def generate_text_with_personality(self, personality: PersonalityProfile, 
                                      topic: str = "general") -> str:
        """
        Generate text that exhibits specific personality traits
        
        Uses LLM to create realistic text matching personality profile
        """
        prompt = f"""Generate a 300-500 word personal essay or narrative text that exhibits these personality traits:

PERSONALITY PROFILE (0-1 scale, 0.5 = neutral):
- Openness: {personality.openness:.2f} (creativity, curiosity, intellectual engagement)
- Conscientiousness: {personality.conscientiousness:.2f} (organization, planning, attention to detail)
- Extraversion: {personality.extraversion:.2f} (social engagement, enthusiasm, expressiveness)
- Agreeableness: {personality.agreeableness:.2f} (cooperation, empathy, politeness)
- Neuroticism: {personality.neuroticism:.2f} (emotional volatility, anxiety, negative affect)

INSTRUCTIONS:
1. Write in first person
2. Include specific entities (people, places, organizations, concepts)
3. Show relationships between entities
4. Match the writing style to the personality:
   - High Openness: Use creative language, abstract concepts, intellectual curiosity
   - Low Openness: Use simple language, concrete topics, practical focus
   - High Conscientiousness: Organized structure, detailed planning, goal-oriented
   - Low Conscientiousness: Stream-of-consciousness, spontaneous, less structured
   - High Extraversion: Social activities, enthusiasm, many people mentioned
   - Low Extraversion: Introspective, solitary activities, few social references
   - High Agreeableness: Empathy, cooperation, positive social interactions
   - Low Agreeableness: Critical, competitive, conflict mentions
   - High Neuroticism: Worry, anxiety, emotional instability, self-doubt
   - Low Neuroticism: Calm, stable, confident tone

5. Topic: {topic}

Generate ONLY the text, no explanations or meta-commentary."""

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"Error generating text: {e}")
            return self._generate_fallback_text(personality)
    
    def _generate_fallback_text(self, personality: PersonalityProfile) -> str:
        """Fallback text generation if API fails"""
        templates = {
            'high_extraversion': "I love spending time with my friends at the university. Yesterday, we organized a big party and invited everyone from our class. It was amazing to see so many people enjoying themselves. I felt energized by all the social interaction.",
            'low_extraversion': "I spent most of the day alone in my room, reading and thinking. I find that I need this quiet time to recharge. Social gatherings can be exhausting, so I prefer smaller, more intimate settings.",
            'high_openness': "I've been exploring fascinating new ideas in philosophy and quantum physics. The intersection of consciousness and reality is particularly intriguing. I love diving deep into abstract concepts and challenging conventional thinking.",
            'low_openness': "I focus on practical, everyday tasks. My routine is simple and straightforward. I prefer dealing with concrete problems rather than abstract theories."
        }
        return random.choice(list(templates.values()))
    
    def extract_ground_truth_entities(self, text: str) -> List[Dict[str, str]]:
        """
        Extract ground truth entities from generated text using LLM
        """
        prompt = f"""Extract ALL entities from this text.

TEXT:
{text}

Return a JSON array with this EXACT format:
[
  {{"name": "Entity Name", "type": "PERSON|ORG|LOC|CONCEPT|EVENT"}},
  ...
]

Return ONLY the JSON array."""

        try:
            response = self.model.generate_content(prompt)
            # Extract JSON from response
            import re
            json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return []
        except Exception as e:
            print(f"Error extracting entities: {e}")
            return []
    
    def extract_ground_truth_relationships(self, text: str, 
                                          entities: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Extract ground truth relationships from generated text using LLM
        """
        if not entities:
            return []
        
        entity_names = [e['name'] for e in entities]
        
        prompt = f"""Given these entities: {', '.join(entity_names)}

Extract ALL relationships from this text:

TEXT:
{text}

Return a JSON array with this EXACT format:
[
  {{"source": "Entity1", "target": "Entity2", "relation": "relation_type"}},
  ...
]

Return ONLY the JSON array."""

        try:
            response = self.model.generate_content(prompt)
            import re
            json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return []
        except Exception as e:
            print(f"Error extracting relationships: {e}")
            return []
    
    def generate_document(self, doc_id: str, profile_type: str = "random",
                         topic: str = "general") -> SyntheticDocument:
        """
        Generate a complete synthetic document with ground truth
        """
        print(f"\nGenerating document {doc_id}...")
        
        # 1. Generate personality profile
        personality = self.generate_personality_profile(profile_type)
        print(f"  Personality: O={personality.openness:.2f}, C={personality.conscientiousness:.2f}, "
              f"E={personality.extraversion:.2f}, A={personality.agreeableness:.2f}, N={personality.neuroticism:.2f}")
        
        # 2. Generate text matching personality
        print(f"  Generating text...")
        text = self.generate_text_with_personality(personality, topic)
        
        # 3. Extract ground truth entities
        print(f"  Extracting ground truth entities...")
        entities = self.extract_ground_truth_entities(text)
        print(f"  Found {len(entities)} entities")
        
        # 4. Extract ground truth relationships
        print(f"  Extracting ground truth relationships...")
        relationships = self.extract_ground_truth_relationships(text, entities)
        print(f"  Found {len(relationships)} relationships")
        
        # 5. Create document
        doc = SyntheticDocument(
            doc_id=doc_id,
            text=text,
            personality=personality,
            entities=entities,
            relationships=relationships,
            metadata={
                'profile_type': profile_type,
                'topic': topic,
                'text_length': len(text),
                'word_count': len(text.split())
            }
        )
        
        print(f"✓ Document {doc_id} generated successfully")
        return doc
    
    def generate_dataset(self, num_documents: int = 20, 
                        output_file: str = "synthetic_dataset.json") -> List[SyntheticDocument]:
        """
        Generate a complete dataset of synthetic documents
        """
        print("=" * 80)
        print(f"Generating Synthetic Dataset: {num_documents} documents")
        print("=" * 80)
        
        documents = []
        topics = ["university life", "work experience", "personal relationships", 
                 "hobbies and interests", "future goals", "past experiences"]
        profile_types = ["random", "extreme_high", "extreme_low", "mixed"]
        
        for i in range(num_documents):
            topic = random.choice(topics)
            profile_type = random.choice(profile_types)
            
            doc = self.generate_document(
                doc_id=f"doc_{i:03d}",
                profile_type=profile_type,
                topic=topic
            )
            documents.append(doc)
        
        # Save to file
        print(f"\nSaving dataset to {output_file}...")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump([doc.to_dict() for doc in documents], f, indent=2, ensure_ascii=False)
        
        print(f"✓ Dataset saved successfully!")
        print("=" * 80)
        print(f"\nDataset Statistics:")
        print(f"  Total documents: {len(documents)}")
        print(f"  Total entities: {sum(len(d.entities) for d in documents)}")
        print(f"  Total relationships: {sum(len(d.relationships) for d in documents)}")
        print(f"  Avg words per doc: {sum(d.metadata['word_count'] for d in documents) / len(documents):.1f}")
        print("=" * 80)
        
        return documents


# Example usage
if __name__ == "__main__":
    # Check for API key
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("⚠ ERROR: GOOGLE_API_KEY not found!")
        print("Set it with: export GOOGLE_API_KEY='your-key-here'")
        exit(1)
    
    # Initialize generator
    generator = SyntheticDataGenerator(api_key)
    
    # Generate dataset
    documents = generator.generate_dataset(
        num_documents=20,
        output_file="synthetic_dataset.json"
    )
    
    # Display sample
    print("\n" + "=" * 80)
    print("Sample Document:")
    print("=" * 80)
    sample = documents[0]
    print(f"\nID: {sample.doc_id}")
    print(f"\nText (first 200 chars):\n{sample.text[:200]}...")
    print(f"\nPersonality:")
    for trait, value in sample.personality.to_dict().items():
        print(f"  {trait}: {value:.2f}")
    print(f"\nEntities: {len(sample.entities)}")
    for entity in sample.entities[:3]:
        print(f"  - {entity['name']} ({entity['type']})")
    print(f"\nRelationships: {len(sample.relationships)}")
    for rel in sample.relationships[:3]:
        print(f"  - {rel['source']} --[{rel['relation']}]--> {rel['target']}")
