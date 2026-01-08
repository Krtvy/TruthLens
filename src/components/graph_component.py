"""
Graph analysis component for TruthLens.
Analyzes review structure and coherence patterns.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import re
from typing import Dict, List
from .base import BaseComponent


# ============================================================================
# GRAPH COMPONENT CLASS
# ============================================================================

class GraphComponent(BaseComponent):
    """
    Structure-based analyzer for fake review detection.
    
    CONCEPT: Graph = Structure of text
    - Nodes = Sentences
    - Edges = Connections between thoughts
    
    WHAT IT ANALYZES:
    1. Sentence count and variety
    2. Average sentence length
    3. Punctuation patterns
    4. Coherence (do sentences connect?)
    5. Structure complexity
    
    WHY GRAPH?
    Fake reviews often have:
    - Random disconnected sentences
    - All same length sentences (bot-like)
    - Poor flow/structure
    
    DESIGN: Stateless, pure analysis
    """
    
    def analyze(self, text: str) -> Dict[str, float]:
        """
        Text structure analyze karke quality score calculate karta hai.
        
        SCORING LOGIC:
        Good structure = Higher score (real likely)
        Poor structure = Lower score (fake likely)
        
        FLOW:
        1. Split into sentences
        2. Analyze sentence patterns
        3. Check variety and coherence
        4. Calculate structure score
        """
        
        # ----------------------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------------------
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        
        # ----------------------------------------------------------------
        # STEP 1: SENTENCE SPLITTING
        # ----------------------------------------------------------------
        
        # Split by sentence-ending punctuation: . ! ?
        # regex splits on these but keeps them
        sentences = re.split(r'[.!?]+', text)
        
        # Clean empty strings
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Count total sentences
        sentence_count = len(sentences)
        
        # Edge case: No sentences found
        if sentence_count == 0:
            return {"score": 0.1, "confidence": 0.8}  # Very suspicious
        
        
        # ----------------------------------------------------------------
        # STEP 2: SENTENCE LENGTH ANALYSIS
        # ----------------------------------------------------------------
        
        # Calculate length of each sentence (word count)
        sentence_lengths = [len(s.split()) for s in sentences]
        
        # Average length
        avg_length = sum(sentence_lengths) / len(sentence_lengths)
        
        # Variance in length (diversity check)
        # If all sentences same length = bot-like behavior
        if len(sentence_lengths) > 1:
            variance = sum((l - avg_length) ** 2 for l in sentence_lengths) / len(sentence_lengths)
            std_dev = variance ** 0.5  # Standard deviation
        else:
            std_dev = 0
        
        
        # ----------------------------------------------------------------
        # STEP 3: STRUCTURE SCORING
        # ----------------------------------------------------------------
        
        score = 0.5  # Neutral start
        
        # Check 1: Sentence count
        # Too few = suspicious (< 2 sentences)
        # Too many = might be padding (> 20 sentences)
        if sentence_count < 2:
            score -= 0.2  # Very short, likely fake
        elif 3 <= sentence_count <= 10:
            score += 0.15  # Good range for real reviews
        elif sentence_count > 20:
            score -= 0.1  # Suspiciously long
        
        
        # Check 2: Average sentence length
        # Real reviews: 8-20 words per sentence
        # Too short (< 5) or too long (> 30) = suspicious
        if 8 <= avg_length <= 20:
            score += 0.15  # Natural range
        elif avg_length < 5:
            score -= 0.2  # Choppy, bot-like
        elif avg_length > 30:
            score -= 0.1  # Run-on sentences
        
        
        # Check 3: Length variety (standard deviation)
        # Good variance = natural writing
        # No variance = all same length = bot
        if std_dev > 3:
            score += 0.1  # Good variety
        elif std_dev < 1:
            score -= 0.15  # Too uniform, suspicious
        
        
        # Check 4: Punctuation diversity
        # Count different punctuation marks
        has_period = '.' in text
        has_comma = ',' in text
        has_question = '?' in text
        
        punct_diversity = sum([has_period, has_comma, has_question])
        
        if punct_diversity >= 2:
            score += 0.1  # Natural punctuation use
        elif punct_diversity == 0:
            score -= 0.15  # No punctuation = poor structure
        
        
        # Check 5: Word diversity (unique words ratio)
        all_words = text.lower().split()
        unique_words = set(all_words)
        
        if len(all_words) > 0:
            diversity_ratio = len(unique_words) / len(all_words)
            
            # High diversity = natural writing
            # Low diversity = repetitive = fake
            if diversity_ratio > 0.7:
                score += 0.1  # Very diverse vocabulary
            elif diversity_ratio < 0.4:
                score -= 0.15  # Too repetitive
        
        
        # ----------------------------------------------------------------
        # STEP 4: FINAL SCORE & CONFIDENCE
        # ----------------------------------------------------------------
        
        # Clamp score between 0 and 1
        final_score = max(0.0, min(1.0, score))
        
        # Confidence based on how many checks we could run
        # More data = more confident
        if sentence_count >= 3 and len(all_words) >= 15:
            confidence = 0.75  # Good amount of data
        elif sentence_count >= 2 and len(all_words) >= 10:
            confidence = 0.65  # Moderate data
        else:
            confidence = 0.5  # Limited data, less confident
        
        return {
            "score": round(final_score, 4),
            "confidence": round(confidence, 4)
        }


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

"""
USAGE:

graph = GraphComponent()

# Well-structured review
result1 = graph.analyze('''
    I purchased this product last month. The quality exceeded my expectations.
    Installation was straightforward, and it works perfectly. 
    Would definitely recommend to others looking for this type of item.
''')
# Result: High score (good structure)

# Poorly structured fake
result2 = graph.analyze("Great! Amazing! Best!")
# Result: Low score (too short, no variety, poor structure)
"""