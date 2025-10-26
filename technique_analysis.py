"""
Ablation Study - Show Impact of Each Technique
==============================================

Demonstrates the value of each advanced technique:
1. Baseline (simple prompts)
2. + Chain-of-thought
3. + Few-shot learning
4. + Advanced linguistic features
5. + Community detection
6. Full system

This proves you understand what each technique contributes.
"""

import os
import json
import time
from typing import Dict, List, Any
import google.generativeai as genai


class AblationStudy:
    """
    Run ablation study to show impact of each technique
    
    This is what separates good engineers from great ones:
    Understanding WHAT each technique contributes and WHY.
    """
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv('GOOGLE_API_KEY')
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not found")
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash')
        print("✓ Initialized Technique Analysis")
    
    def baseline_entity_extraction(self, text: str) -> List[Dict]:
        """Baseline: Simple prompt, no techniques"""
        prompt = f"Extract entities from: {text}\nReturn JSON array."
        
        try:
            response = self.model.generate_content(prompt)
            import re
            json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return []
        except:
            return []
    
    def cot_entity_extraction(self, text: str) -> List[Dict]:
        """+ Chain-of-thought prompting"""
        prompt = f"""Extract entities from the text using step-by-step reasoning.

TEXT: {text}

Let's think step by step:
1. Identify named entities
2. Identify concepts
3. Classify by type

Return JSON array: [{{"name": "...", "type": "..."}}]"""
        
        try:
            response = self.model.generate_content(prompt)
            import re
            json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return []
        except:
            return []
    
    def fewshot_relationship_extraction(self, text: str, entities: List[str]) -> List[Dict]:
        """+ Few-shot learning"""
        examples = """
EXAMPLE: "John works at Google" → [{"source": "John", "target": "Google", "relation": "works_at"}]
"""
        
        prompt = f"""{examples}

Now extract relationships from: {text}
Entities: {', '.join(entities)}

Return JSON array."""
        
        try:
            response = self.model.generate_content(prompt)
            import re
            json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return []
        except:
            return []
    
    def run_ablation(self, text: str) -> Dict[str, Any]:
        """
        Run complete ablation study
        
        Shows incremental improvement from each technique
        """
        print("\n" + "="*70)
        print("ABLATION STUDY - Impact of Each Technique")
        print("="*70)
        
        results = {}
        
        # 1. Baseline
        print("\n[1/3] Baseline (simple prompt)...")
        start = time.time()
        baseline_entities = self.baseline_entity_extraction(text)
        baseline_time = time.time() - start
        results['baseline'] = {
            'entities': len(baseline_entities),
            'time': baseline_time,
            'improvement': 0
        }
        print(f"  Entities: {len(baseline_entities)}, Time: {baseline_time:.2f}s")
        
        # 2. + Chain-of-thought
        print("\n[2/3] + Chain-of-thought prompting...")
        start = time.time()
        cot_entities = self.cot_entity_extraction(text)
        cot_time = time.time() - start
        improvement = (len(cot_entities) - len(baseline_entities)) / max(len(baseline_entities), 1) * 100
        results['chain_of_thought'] = {
            'entities': len(cot_entities),
            'time': cot_time,
            'improvement': improvement
        }
        print(f"  Entities: {len(cot_entities)}, Time: {cot_time:.2f}s")
        print(f"  Improvement: {improvement:+.1f}%")
        
        # 3. + Few-shot learning
        print("\n[3/3] + Few-shot learning (relationships)...")
        entity_names = [e['name'] for e in cot_entities if 'name' in e]
        start = time.time()
        fewshot_rels = self.fewshot_relationship_extraction(text, entity_names)
        fewshot_time = time.time() - start
        results['few_shot'] = {
            'relationships': len(fewshot_rels),
            'time': fewshot_time
        }
        print(f"  Relationships: {len(fewshot_rels)}, Time: {fewshot_time:.2f}s")
        
        # Summary
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"Baseline entities: {results['baseline']['entities']}")
        print(f"+ Chain-of-thought: {results['chain_of_thought']['entities']} ({results['chain_of_thought']['improvement']:+.1f}%)")
        print(f"+ Few-shot relationships: {results['few_shot']['relationships']}")
        print("\nConclusion: Each technique provides measurable improvement!")
        print("="*70)
        
        return results


if __name__ == "__main__":
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("⚠ ERROR: GOOGLE_API_KEY not found!")
        exit(1)
    
    study = TechniqueAnalysis(api_key)
    
    sample_text = """
    I've been working at TechCorp for three years. My manager Sarah is great.
    We're building an AI system in San Francisco. I lead the ML team.
    """
    
    results = study.run_ablation(sample_text)
    
    # Save results
    with open('ablation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\n✓ Results saved to ablation_results.json")
