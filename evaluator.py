"""
Evaluation Script for Synthetic Knowledge Graph System
======================================================

Evaluates the KG extraction system on synthetic data with ground truth.

Metrics (LLM-Guided Design):
- Entity Extraction: Precision, Recall, F1
- Relationship Extraction: Precision, Recall, F1
- Personality Prediction: MAE (Mean Absolute Error), RMSE
- Overall system performance
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Tuple
from knowledge_graph_extractor import KnowledgeGraphExtractor


def calculate_entity_metrics(predicted: List[Dict], ground_truth: List[Dict]) -> Dict[str, float]:
    """
    Calculate precision, recall, F1 for entity extraction
    
    Matching criteria: Same name (case-insensitive)
    """
    pred_names = set(e['name'].lower() for e in predicted)
    true_names = set(e['name'].lower() for e in ground_truth)
    
    if not pred_names and not true_names:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    
    if not pred_names:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    if not true_names:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    # Calculate metrics
    true_positives = len(pred_names & true_names)
    false_positives = len(pred_names - true_names)
    false_negatives = len(true_names - pred_names)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }


def calculate_relationship_metrics(predicted: List[Dict], ground_truth: List[Dict]) -> Dict[str, float]:
    """
    Calculate precision, recall, F1 for relationship extraction
    
    Matching criteria: Same source, target, and relation (case-insensitive)
    """
    def normalize_rel(r):
        return (r['source'].lower(), r['target'].lower(), r['relation'].lower())
    
    pred_rels = set(normalize_rel(r) for r in predicted)
    true_rels = set(normalize_rel(r) for r in ground_truth)
    
    if not pred_rels and not true_rels:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    
    if not pred_rels:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    if not true_rels:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    true_positives = len(pred_rels & true_rels)
    false_positives = len(pred_rels - true_rels)
    false_negatives = len(true_rels - pred_rels)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }


def calculate_personality_metrics(predicted: Dict[str, float], 
                                  ground_truth: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate MAE and RMSE for personality prediction
    
    Metrics:
    - MAE: Mean Absolute Error (lower is better)
    - RMSE: Root Mean Squared Error (lower is better)
    """
    traits = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
    
    errors = []
    squared_errors = []
    per_trait_errors = {}
    
    for trait in traits:
        pred_val = predicted.get(trait, 0.5)
        true_val = ground_truth.get(trait, 0.5)
        error = abs(pred_val - true_val)
        errors.append(error)
        squared_errors.append(error ** 2)
        per_trait_errors[trait] = error
    
    mae = np.mean(errors)
    rmse = np.sqrt(np.mean(squared_errors))
    
    return {
        'mae': mae,
        'rmse': rmse,
        **{f'{trait}_error': per_trait_errors[trait] for trait in traits}
    }


def evaluate_system(dataset_file: str = "synthetic_dataset.json",
                   num_samples: int = None) -> Dict[str, Any]:
    """
    Evaluate the complete KG extraction system
    
    Args:
        dataset_file: Path to synthetic dataset JSON
        num_samples: Number of samples to evaluate (None = all)
    
    Returns:
        Comprehensive evaluation results
    """
    print("=" * 80)
    print("EVALUATING KNOWLEDGE GRAPH EXTRACTION SYSTEM")
    print("=" * 80)
    
    # Load synthetic dataset
    print(f"\nLoading dataset from {dataset_file}...")
    with open(dataset_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    if num_samples:
        dataset = dataset[:num_samples]
    
    print(f"✓ Loaded {len(dataset)} documents")
    
    # Initialize extractor
    extractor = KnowledgeGraphExtractor()
    
    # Evaluation results
    results = {
        'entity_metrics': [],
        'relationship_metrics': [],
        'personality_metrics': [],
        'detailed_results': []
    }
    
    # Evaluate each document
    for i, doc in enumerate(dataset):
        print(f"\n{'='*80}")
        print(f"Evaluating Document {i+1}/{len(dataset)}: {doc['doc_id']}")
        print(f"{'='*80}")
        
        # Extract KG
        kg = extractor.extract_knowledge_graph(doc['text'], doc['doc_id'])
        
        # Evaluate entities
        entity_metrics = calculate_entity_metrics(kg['entities'], doc['entities'])
        results['entity_metrics'].append(entity_metrics)
        print(f"\nEntity Extraction:")
        print(f"  Precision: {entity_metrics['precision']:.3f}")
        print(f"  Recall: {entity_metrics['recall']:.3f}")
        print(f"  F1: {entity_metrics['f1']:.3f}")
        
        # Evaluate relationships
        rel_metrics = calculate_relationship_metrics(kg['relationships'], doc['relationships'])
        results['relationship_metrics'].append(rel_metrics)
        print(f"\nRelationship Extraction:")
        print(f"  Precision: {rel_metrics['precision']:.3f}")
        print(f"  Recall: {rel_metrics['recall']:.3f}")
        print(f"  F1: {rel_metrics['f1']:.3f}")
        
        # Evaluate personality
        personality_metrics = calculate_personality_metrics(kg['personality'], doc['personality'])
        results['personality_metrics'].append(personality_metrics)
        print(f"\nPersonality Prediction:")
        print(f"  MAE: {personality_metrics['mae']:.3f}")
        print(f"  RMSE: {personality_metrics['rmse']:.3f}")
        
        # Store detailed results
        results['detailed_results'].append({
            'doc_id': doc['doc_id'],
            'entity_metrics': entity_metrics,
            'relationship_metrics': rel_metrics,
            'personality_metrics': personality_metrics,
            'predicted_personality': kg['personality'],
            'ground_truth_personality': doc['personality']
        })
    
    # Calculate aggregate metrics
    print(f"\n{'='*80}")
    print("AGGREGATE RESULTS")
    print(f"{'='*80}")
    
    # Entity metrics
    avg_entity_precision = np.mean([m['precision'] for m in results['entity_metrics']])
    avg_entity_recall = np.mean([m['recall'] for m in results['entity_metrics']])
    avg_entity_f1 = np.mean([m['f1'] for m in results['entity_metrics']])
    
    print(f"\nEntity Extraction (Average):")
    print(f"  Precision: {avg_entity_precision:.3f}")
    print(f"  Recall: {avg_entity_recall:.3f}")
    print(f"  F1: {avg_entity_f1:.3f}")
    
    # Relationship metrics
    avg_rel_precision = np.mean([m['precision'] for m in results['relationship_metrics']])
    avg_rel_recall = np.mean([m['recall'] for m in results['relationship_metrics']])
    avg_rel_f1 = np.mean([m['f1'] for m in results['relationship_metrics']])
    
    print(f"\nRelationship Extraction (Average):")
    print(f"  Precision: {avg_rel_precision:.3f}")
    print(f"  Recall: {avg_rel_recall:.3f}")
    print(f"  F1: {avg_rel_f1:.3f}")
    
    # Personality metrics
    avg_mae = np.mean([m['mae'] for m in results['personality_metrics']])
    avg_rmse = np.mean([m['rmse'] for m in results['personality_metrics']])
    
    print(f"\nPersonality Prediction (Average):")
    print(f"  MAE: {avg_mae:.3f}")
    print(f"  RMSE: {avg_rmse:.3f}")
    
    # Per-trait errors
    traits = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
    print(f"\nPer-Trait MAE:")
    for trait in traits:
        trait_errors = [m[f'{trait}_error'] for m in results['personality_metrics']]
        avg_trait_error = np.mean(trait_errors)
        print(f"  {trait.capitalize()}: {avg_trait_error:.3f}")
    
    # Summary
    results['summary'] = {
        'num_documents': len(dataset),
        'entity_extraction': {
            'precision': avg_entity_precision,
            'recall': avg_entity_recall,
            'f1': avg_entity_f1
        },
        'relationship_extraction': {
            'precision': avg_rel_precision,
            'recall': avg_rel_recall,
            'f1': avg_rel_f1
        },
        'personality_prediction': {
            'mae': avg_mae,
            'rmse': avg_rmse,
            'per_trait_mae': {
                trait: np.mean([m[f'{trait}_error'] for m in results['personality_metrics']])
                for trait in traits
            }
        }
    }
    
    # Save results
    output_file = "evaluation_results.json"
    print(f"\nSaving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved!")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    # Check for API key
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("⚠ ERROR: GOOGLE_API_KEY not found!")
        print("Set it with: export GOOGLE_API_KEY='your-key-here'")
        exit(1)
    
    # Run evaluation
    results = evaluate_system(
        dataset_file="synthetic_dataset.json",
        num_samples=5  # Evaluate first 5 documents (change to None for all)
    )
    
    print("\n✓ Evaluation complete!")
    print("Check evaluation_results.json for detailed results.")
