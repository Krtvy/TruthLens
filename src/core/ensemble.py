"""
Ensemble system for TruthLens.
Combines multiple analysis components using weighted voting.
"""

# ============================================================================
# IMPORTS
# ============================================================================

from typing import Dict, List
import time

# Import all our components
# .. means parent directory (from src/)
from ..components.text_component import TextComponent
from ..components.behavioral_component import BehavioralComponent
from ..components.graph_component import GraphComponent


# ============================================================================
# ENSEMBLE CLASS
# ============================================================================

class EnsembleAnalyzer:
    """
    Combines multiple analyzers using weighted ensemble approach.
    
    ARCHITECTURE: Modular Ensemble
    ┌─────────────────────────────────┐
    │      Review Text Input          │
    └────────────┬────────────────────┘
                 │
         ┌───────┴───────┐
         │   ENSEMBLE    │
         └───────┬───────┘
                 │
        ┌────────┼────────┐
        │        │        │
    ┌───▼───┐ ┌─▼──┐ ┌───▼────┐
    │ Text  │ │Behav│ │ Graph  │
    │Compon.│ │Comp.│ │Componen│
    └───┬───┘ └─┬──┘ └───┬────┘
        │       │        │
        └───────┼────────┘
                │
         ┌──────▼───────┐
         │  Weighted    │
         │   Voting     │
         └──────┬───────┘
                │
         ┌──────▼───────┐
         │Final Prediction│
         └──────────────┘
    
    WEIGHTS:
    - Text (DistilBERT): 0.6 (60%) - Most reliable, ML-based
    - Behavioral: 0.25 (25%) - Good for obvious fakes
    - Graph: 0.15 (15%) - Supporting evidence
    
    WHY THESE WEIGHTS?
    Text component trained on 40k examples = most accurate
    Behavioral catches obvious spam patterns
    Graph provides structural context
    
    DESIGN DECISIONS:
    1. Components run in parallel (can be async later)
    2. Individual scores are weighted and combined
    3. Confidence is also averaged
    4. Provides breakdown for explainability
    """
    
    def __init__(self):
        """
        Initialize ensemble with all components.
        
        INITIALIZATION:
        - Create instances of each component
        - TextComponent will load model (singleton, one-time)
        - Behavioral & Graph are lightweight (no loading)
        
        TIMING:
        First init will take ~5 seconds (model loading)
        Subsequent calls instant (cached model)
        """
        
        print("🔧 Initializing Ensemble Analyzer...")
        
        # Component weights - sum must be 1.0
        self.weights = {
            'text': 0.60,        # ML model - most reliable
            'behavioral': 0.25,  # Pattern matching - good for obvious cases
            'graph': 0.15        # Structure - supporting evidence
        }
        
        # Initialize components
        print("   Loading Text Component (DistilBERT)...")
        self.text_analyzer = TextComponent()
        
        print("   Loading Behavioral Component...")
        self.behavioral_analyzer = BehavioralComponent()
        
        print("   Loading Graph Component...")
        self.graph_analyzer = GraphComponent()
        
        print("✅ Ensemble ready!\n")
    
    
    def analyze(self, text: str) -> Dict:
        """
        Review ko analyze karke final prediction deta hai.
        
        PROCESS:
        1. Run all three components
        2. Collect individual scores
        3. Apply weights
        4. Calculate final score
        5. Determine prediction (fake/real)
        6. Return detailed results
        
        INPUT:
        - text (str): Review text to analyze
        
        OUTPUT:
        - Dict with:
          - prediction: "fake" or "real"
          - confidence: 0-1 (how sure we are)
          - score: 0-1 (0=fake, 1=real)
          - breakdown: Individual component scores
          - processing_time_ms: Time taken
        
        EXAMPLE OUTPUT:
        {
            "prediction": "fake",
            "confidence": 0.87,
            "score": 0.23,
            "breakdown": {
                "text": {"score": 0.15, "confidence": 0.92},
                "behavioral": {"score": 0.10, "confidence": 0.85},
                "graph": {"score": 0.35, "confidence": 0.70}
            },
            "processing_time_ms": 156.32
        }
        """
        
        # ----------------------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------------------
        if not text or not text.strip():
            raise ValueError("Review text cannot be empty")
        
        # Start timing
        start_time = time.time()
        
        
        # ----------------------------------------------------------------
        # STEP 1: RUN ALL COMPONENTS
        # ----------------------------------------------------------------
        
        # Run text analysis (ML-based)
        # This is the slowest (~100ms) but most accurate
        text_result = self.text_analyzer.analyze(text)
        
        # Run behavioral analysis (rule-based)
        # Fast (~1ms)
        behavioral_result = self.behavioral_analyzer.analyze(text)
        
        # Run graph analysis (structure-based)
        # Fast (~2ms)
        graph_result = self.graph_analyzer.analyze(text)
        
        
        # ----------------------------------------------------------------
        # STEP 2: WEIGHTED COMBINATION
        # ----------------------------------------------------------------
        
        # Extract scores from each component
        text_score = text_result['score']
        behavioral_score = behavioral_result['score']
        graph_score = graph_result['score']
        
        # Calculate weighted final score
        # Formula: (text_weight * text_score) + (behavioral_weight * behavioral_score) + ...
        final_score = (
            self.weights['text'] * text_score +
            self.weights['behavioral'] * behavioral_score +
            self.weights['graph'] * graph_score
        )
        
        # Example calculation:
        # text: 0.2 * 0.6 = 0.12
        # behavioral: 0.1 * 0.25 = 0.025
        # graph: 0.3 * 0.15 = 0.045
        # final = 0.12 + 0.025 + 0.045 = 0.19 (fake likely)
        
        
        # ----------------------------------------------------------------
        # STEP 3: CONFIDENCE CALCULATION
        # ----------------------------------------------------------------
        
        # Average confidence from all components
        # Higher when components agree
        avg_confidence = (
            text_result['confidence'] * self.weights['text'] +
            behavioral_result['confidence'] * self.weights['behavioral'] +
            graph_result['confidence'] * self.weights['graph']
        )
        
        # Check agreement - do components agree on direction?
        # If all point same way (all <0.5 or all >0.5), boost confidence
        scores = [text_score, behavioral_score, graph_score]
        all_fake = all(s < 0.5 for s in scores)
        all_real = all(s > 0.5 for s in scores)
        
        if all_fake or all_real:
            # Strong agreement - boost confidence by 10%
            avg_confidence = min(0.99, avg_confidence * 1.1)
        
        
        # ----------------------------------------------------------------
        # STEP 4: FINAL PREDICTION
        # ----------------------------------------------------------------
        
        # Threshold: 0.5 is the decision boundary
        # < 0.5 = Fake
        # > 0.5 = Real
        if final_score < 0.5:
            prediction = "fake"
        else:
            prediction = "real"
        
        
        # ----------------------------------------------------------------
        # STEP 5: CALCULATE PROCESSING TIME
        # ----------------------------------------------------------------
        
        end_time = time.time()
        processing_time_ms = (end_time - start_time) * 1000  # Convert to milliseconds
        
        
        # ----------------------------------------------------------------
        # STEP 6: BUILD RESPONSE
        # ----------------------------------------------------------------
        
        return {
            "prediction": prediction,
            "confidence": round(avg_confidence, 4),
            "score": round(final_score, 4),
            "breakdown": {
                "text": {
                    "score": round(text_score, 4),
                    "confidence": round(text_result['confidence'], 4),
                    "weight": self.weights['text']
                },
                "behavioral": {
                    "score": round(behavioral_score, 4),
                    "confidence": round(behavioral_result['confidence'], 4),
                    "weight": self.weights['behavioral']
                },
                "graph": {
                    "score": round(graph_score, 4),
                    "confidence": round(graph_result['confidence'], 4),
                    "weight": self.weights['graph']
                }
            },
            "processing_time_ms": round(processing_time_ms, 2)
        }
    
    
    def get_component_weights(self) -> Dict[str, float]:
        """
        Current weights return karta hai.
        Useful for debugging/monitoring.
        """
        return self.weights.copy()
    
    
    def update_weights(self, new_weights: Dict[str, float]):
        """
        Weights update karta hai (tuning ke liye).
        
        VALIDATION:
        - Sum must be 1.0
        - All weights must be positive
        
        USE CASE:
        Production mein performance dekh ke weights tune kar sakte hain
        Example: Agar behavioral component zyada false positives de raha,
                 uska weight kam kar sakte hain
        """
        # Validate sum = 1.0
        total = sum(new_weights.values())
        if abs(total - 1.0) > 0.01:  # Allow small floating point error
            raise ValueError(f"Weights must sum to 1.0, got {total}")
        
        # Validate all positive
        if any(w < 0 for w in new_weights.values()):
            raise ValueError("All weights must be positive")
        
        self.weights = new_weights
        print(f"✓ Weights updated: {self.weights}")


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

"""
USAGE:

# Initialize once (loads model)
ensemble = EnsembleAnalyzer()

# Analyze review
result = ensemble.analyze("This product is amazing! Best purchase ever!!!")

# Result will be:
{
    "prediction": "fake",
    "confidence": 0.8523,
    "score": 0.2341,
    "breakdown": {
        "text": {"score": 0.15, "confidence": 0.92, "weight": 0.6},
        "behavioral": {"score": 0.10, "confidence": 0.85, "weight": 0.25},
        "graph": {"score": 0.35, "confidence": 0.70, "weight": 0.15}
    },
    "processing_time_ms": 156.32
}

# Can see which component contributed how much
# Text (ML) had most weight and lowest score → strong fake signal
# Behavioral also flagged as fake
# Graph was neutral but lower weight
# Final: Fake with high confidence
"""