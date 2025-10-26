"""
Complete Pipeline Runner - Knowledge Graph Construction
=======================================================

Runs the entire pipeline from data generation to evaluation.

Usage:
    python run_complete_pipeline.py --num-docs 20 --eval-samples 5
"""

import os
import sys
import argparse
import json
from datetime import datetime


def check_api_key():
    """Check if GOOGLE_API_KEY is set"""
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("❌ ERROR: GOOGLE_API_KEY not found!")
        print("\nPlease set your API key:")
        print("  export GOOGLE_API_KEY='your-gemini-api-key-here'")
        print("\nGet a free API key at: https://ai.google.dev/")
        return False
    print("✓ GOOGLE_API_KEY found")
    return True


def run_data_generation(num_documents):
    """Generate synthetic dataset"""
    print("\n" + "="*80)
    print("STEP 1: GENERATING SYNTHETIC DATASET")
    print("="*80)
    
    from data_generator import SyntheticDataGenerator
    
    generator = SyntheticDataGenerator()
    documents = generator.generate_dataset(
        num_documents=num_documents,
        output_file="synthetic_dataset.json"
    )
    
    print(f"\n✓ Generated {len(documents)} documents")
    return documents


def run_evaluation(num_samples):
    """Run evaluation on synthetic dataset"""
    print("\n" + "="*80)
    print("STEP 2: EVALUATING SYSTEM")
    print("="*80)
    
    from evaluator import evaluate_system
    
    results = evaluate_system(
        dataset_file="synthetic_dataset.json",
        num_samples=num_samples
    )
    
    return results


def generate_summary_report(results, num_docs, num_eval):
    """Generate a summary report"""
    print("\n" + "="*80)
    print("FINAL SUMMARY REPORT")
    print("="*80)
    
    summary = results['summary']
    
    print(f"\n📊 Dataset Statistics:")
    print(f"  Total documents generated: {num_docs}")
    print(f"  Documents evaluated: {num_eval}")
    
    print(f"\n🎯 Entity Extraction Performance:")
    print(f"  Precision: {summary['entity_extraction']['precision']:.3f}")
    print(f"  Recall:    {summary['entity_extraction']['recall']:.3f}")
    print(f"  F1 Score:  {summary['entity_extraction']['f1']:.3f}")
    
    print(f"\n🔗 Relationship Extraction Performance:")
    print(f"  Precision: {summary['relationship_extraction']['precision']:.3f}")
    print(f"  Recall:    {summary['relationship_extraction']['recall']:.3f}")
    print(f"  F1 Score:  {summary['relationship_extraction']['f1']:.3f}")
    
    print(f"\n🧠 Personality Prediction Performance:")
    print(f"  MAE:  {summary['personality_prediction']['mae']:.3f}")
    print(f"  RMSE: {summary['personality_prediction']['rmse']:.3f}")
    
    print(f"\n📈 Per-Trait MAE:")
    for trait, mae in summary['personality_prediction']['per_trait_mae'].items():
        print(f"  {trait.capitalize():20s}: {mae:.3f}")
    
    # Performance rating
    print(f"\n⭐ Performance Rating:")
    
    entity_f1 = summary['entity_extraction']['f1']
    rel_f1 = summary['relationship_extraction']['f1']
    pers_mae = summary['personality_prediction']['mae']
    
    if entity_f1 > 0.75:
        print(f"  Entity Extraction:      EXCELLENT ⭐⭐⭐")
    elif entity_f1 > 0.65:
        print(f"  Entity Extraction:      GOOD ⭐⭐")
    else:
        print(f"  Entity Extraction:      ACCEPTABLE ⭐")
    
    if rel_f1 > 0.70:
        print(f"  Relationship Extraction: EXCELLENT ⭐⭐⭐")
    elif rel_f1 > 0.60:
        print(f"  Relationship Extraction: GOOD ⭐⭐")
    else:
        print(f"  Relationship Extraction: ACCEPTABLE ⭐")
    
    if pers_mae < 0.20:
        print(f"  Personality Prediction:  EXCELLENT ⭐⭐⭐")
    elif pers_mae < 0.30:
        print(f"  Personality Prediction:  GOOD ⭐⭐")
    else:
        print(f"  Personality Prediction:  ACCEPTABLE ⭐")
    
    print(f"\n📁 Output Files:")
    print(f"  synthetic_dataset.json      - Generated synthetic data")
    print(f"  evaluation_results.json     - Detailed evaluation results")
    
    print("\n" + "="*80)
    print("✓ PIPELINE COMPLETE!")
    print("="*80)
    
    # Save summary
    summary_file = "pipeline_summary.json"
    with open(summary_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'num_documents_generated': num_docs,
            'num_documents_evaluated': num_eval,
            'results': summary
        }, f, indent=2)
    
    print(f"\n💾 Summary saved to: {summary_file}")


def main():
    """Main pipeline runner"""
    parser = argparse.ArgumentParser(
        description='Run complete KG construction pipeline'
    )
    parser.add_argument(
        '--num-docs',
        type=int,
        default=20,
        help='Number of synthetic documents to generate (default: 20)'
    )
    parser.add_argument(
        '--eval-samples',
        type=int,
        default=5,
        help='Number of documents to evaluate (default: 5, use -1 for all)'
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("KNOWLEDGE GRAPH CONSTRUCTION - COMPLETE PIPELINE")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Documents to generate: {args.num_docs}")
    print(f"  Documents to evaluate: {args.eval_samples if args.eval_samples > 0 else 'ALL'}")
    
    # Check API key
    if not check_api_key():
        sys.exit(1)
    
    try:
        # Step 1: Generate synthetic data
        documents = run_data_generation(args.num_docs)
        
        # Step 2: Run evaluation
        eval_samples = args.eval_samples if args.eval_samples > 0 else None
        results = run_evaluation(eval_samples)
        
        # Step 3: Generate summary
        num_evaluated = eval_samples if eval_samples else len(documents)
        generate_summary_report(results, args.num_docs, num_evaluated)
        
        print("\n🎉 SUCCESS! All steps completed.")
        print("\nNext steps:")
        print("  1. Review evaluation_results.json for detailed metrics")
        print("  2. Check TECHNICAL_REPORT.md for design explanations")
        print("  3. See README_SYNTHETIC.md for usage guide")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
