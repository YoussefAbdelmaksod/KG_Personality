"""
Professional Visualization Generator
Creates clean, publication-quality visualizations from evaluation results
"""

import json
import sys

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    print("ERROR: Install matplotlib: pip install matplotlib numpy")
    sys.exit(1)

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


def create_kg_network(dataset_file="synthetic_dataset.json"):
    """Visualization 1: Knowledge Graph Network"""
    if not HAS_NETWORKX:
        print("Skipping KG network (requires networkx)")
        return False
    
    with open(dataset_file) as f:
        data = json.load(f)
    
    doc = next((d for d in data if isinstance(d, dict) and d.get('entities')), None)
    if not doc:
        return False
    
    G = nx.Graph()
    for entity in doc['entities']:
        G.add_node(entity['name'], type=entity['type'])
    for rel in doc['relationships']:
        if rel['source'] in G.nodes and rel['target'] in G.nodes:
            G.add_edge(rel['source'], rel['target'])
    
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_size=1500, node_color='#4A90E2',
                          alpha=0.9, edgecolors='black', linewidths=2, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=2, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold', ax=ax)
    
    ax.set_title(f'Knowledge Graph\n{len(G.nodes)} Entities, {len(G.edges)} Relationships',
                fontsize=14, fontweight='bold', pad=15)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('kg_network.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ kg_network.png")
    return True


def create_personality_comparison(results_file="evaluation_results.json"):
    """Visualization 2: Personality Prediction Comparison"""
    with open(results_file) as f:
        results = json.load(f)
    
    doc = results['detailed_results'][0]
    pred = doc['predicted_personality']
    truth = doc['ground_truth_personality']
    
    traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
    pred_vals = [pred[t.lower()] for t in traits]
    true_vals = [truth[t.lower()] for t in traits]
    
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    
    x = np.arange(len(traits))
    width = 0.35
    
    ax.bar(x - width/2, true_vals, width, label='Ground Truth',
           color='#2E7D32', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.bar(x + width/2, pred_vals, width, label='Predicted',
           color='#1976D2', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('Score', fontweight='bold', fontsize=11)
    ax.set_title('Personality Prediction Accuracy', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(traits, rotation=45, ha='right')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig('personality_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ personality_comparison.png")
    return True


def create_metrics_dashboard(results_file="evaluation_results.json"):
    """Visualization 3: Evaluation Metrics"""
    with open(results_file) as f:
        results = json.load(f)
    
    summary = results['summary']
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10), facecolor='white')
    fig.suptitle('Evaluation Metrics', fontsize=16, fontweight='bold', y=0.98)
    
    # Entity metrics
    entity = summary['entity_extraction']
    metrics = ['Precision', 'Recall', 'F1']
    values = [entity['precision'], entity['recall'], entity['f1']]
    ax1.bar(metrics, values, color=['#2E7D32', '#1976D2', '#F57C00'],
            alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylim(0, 1.1)
    ax1.set_title('Entity Extraction', fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    for i, v in enumerate(values):
        ax1.text(i, v + 0.03, f'{v:.3f}', ha='center', fontweight='bold')
    
    # Personality MAE per trait
    per_trait = summary['personality_prediction']['per_trait_mae']
    traits = list(per_trait.keys())
    trait_vals = list(per_trait.values())
    ax2.barh(traits, trait_vals, color='#1976D2', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_xlabel('MAE', fontweight='bold')
    ax2.set_title('Personality Error (per trait)', fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    for i, v in enumerate(trait_vals):
        ax2.text(v + 0.005, i, f'{v:.3f}', va='center', fontweight='bold', fontsize=9)
    
    # Overall summary
    ax3.axis('off')
    summary_text = f"""Entity Extraction:
  F1: {entity['f1']:.3f}
  
Personality Prediction:
  MAE: {summary['personality_prediction']['mae']:.3f}
  RMSE: {summary['personality_prediction']['rmse']:.3f}
  
Documents: {summary['num_documents']}"""
    ax3.text(0.1, 0.5, summary_text, fontsize=11, fontfamily='monospace',
            verticalalignment='center')
    
    # Comparison to baseline
    ax4.bar(['Entity F1', 'Personality\nMAE'], 
           [entity['f1'], summary['personality_prediction']['mae']],
           color=['#2E7D32', '#1976D2'], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.set_title('Overall Performance', fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evaluation_metrics.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ evaluation_metrics.png")
    return True


def main():
    print("\nGenerating visualizations...")
    
    if not HAS_MATPLOTLIB:
        return
    
    count = 0
    if create_kg_network():
        count += 1
    if create_personality_comparison():
        count += 1
    if create_metrics_dashboard():
        count += 1
    
    print(f"\n✓ Created {count} visualizations\n")


if __name__ == "__main__":
    main()
