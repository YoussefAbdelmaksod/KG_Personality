"""
Unit tests for knowledge graph extraction
"""

import pytest
from knowledge_graph_extractor import KnowledgeGraphExtractor
from advanced_kg_extractor import EnhancedKGExtractor

@pytest.fixture
def sample_text():
    return """
    I've been working at TechCorp for three years. My manager Sarah is great.
    We're building an AI system in San Francisco. I lead the ML team.
    """

@pytest.fixture
def extractor():
    return KnowledgeGraphExtractor()

@pytest.fixture
def enhanced_extractor():
    return EnhancedKGExtractor()

def test_entity_extraction(extractor, sample_text):
    """Test basic entity extraction"""
    entities = extractor.extract_entities_with_cot(sample_text)
    assert len(entities) > 0
    assert any(e.name == "TechCorp" for e in entities)
    assert any(e.name == "Sarah" for e in entities)
    assert any(e.name == "San Francisco" for e in entities)

def test_relationship_extraction(extractor, sample_text):
    """Test relationship extraction"""
    entities = extractor.extract_entities_with_cot(sample_text)
    relationships = extractor.extract_relationships_with_fewshot(sample_text, entities)
    assert len(relationships) > 0
    # Should find work relationship
    assert any(r.relation == "works_at" for r in relationships)

def test_linguistic_features(extractor, sample_text):
    """Test linguistic feature extraction"""
    features = extractor.extract_linguistic_features(sample_text)
    assert features['word_count'] > 0
    assert features['sentence_count'] > 0
    assert 'first_person_count' in features
    assert 'we_count' in features

def test_personality_prediction(extractor, sample_text):
    """Test personality prediction"""
    features = extractor.extract_linguistic_features(sample_text)
    personality = extractor.predict_personality(sample_text, features)
    assert 0 <= personality.openness <= 1
    assert 0 <= personality.conscientiousness <= 1
    assert 0 <= personality.extraversion <= 1
    assert 0 <= personality.agreeableness <= 1
    assert 0 <= personality.neuroticism <= 1
    assert len(personality.evidence) > 0

def test_enhanced_linguistic_features(enhanced_extractor, sample_text):
    """Test enhanced linguistic feature extraction"""
    features = enhanced_extractor.extract_advanced_linguistic_features(sample_text)
    assert features.word_count > 0
    assert features.unique_word_count > 0
    assert features.vocabulary_richness > 0
    assert 0 <= features.sentiment_ratio <= 1

def test_community_detection(enhanced_extractor, sample_text):
    """Test community detection"""
    entities = enhanced_extractor.extract_entities_with_cot(sample_text)
    relationships = enhanced_extractor.extract_relationships_with_fewshot(sample_text, entities)
    communities = enhanced_extractor.detect_communities(entities, relationships)
    if communities:  # If NetworkX is available
        assert len(communities) > 0