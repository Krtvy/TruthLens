"""
Behavioral analysis component for TruthLens.
Detects fake reviews based on writing patterns and behavior.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import re  # Regular expressions for pattern matching
from typing import Dict
from .base import BaseComponent  # Our base class


# ============================================================================
# BEHAVIORAL COMPONENT CLASS
# ============================================================================

class BehavioralComponent(BaseComponent):
    """
    Rule-based behavioral analyzer for fake review detection.
    
    APPROACH: Pattern matching and heuristics
    No ML model - fast, explainable, lightweight
    
    WHAT IT DETECTS:
    1. Excessive punctuation (!!!, ???)
    2. ALL CAPS usage (AMAZING PRODUCT)
    3. Repetitive words (great great great)
    4. Suspiciously short reviews
    5. Keyword spam (best, amazing, highly recommend)
    
    DESIGN: Stateless
    Kyun? Koi model load nahi, pure calculations
    Har call independent hai
    """
    
    # Fake indicators - common spam patterns
    SPAM_KEYWORDS = [
        'amazing', 'best ever', 'highly recommend', 'must buy',
        'life changing', 'incredible', 'awesome', 'perfect'
    ]
    
    def analyze(self, text: str) -> Dict[str, float]:
        """
        Behavioral patterns analyze karke fake probability calculate karta hai.
        
        SCORING LOGIC:
        - Start with 0.5 (neutral)
        - Each suspicious pattern adds penalty
        - Final score: 0 (definitely fake) to 1 (definitely real)
        
        FLOW:
        1. Check exclamation marks
        2. Check ALL CAPS
        3. Check repetition
        4. Check length
        5. Check spam keywords
        6. Calculate final score
        """
        
        # ----------------------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------------------
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        
        # ----------------------------------------------------------------
        # INITIALIZE SCORING
        # ----------------------------------------------------------------
        
        # Neutral score se start - 0.5 means "don't know"
        score = 0.5
        
        # Suspicion points - har red flag pe increase hoga
        suspicion = 0.0
        
        
        # ----------------------------------------------------------------
        # CHECK 1: Exclamation Mark Abuse
        # ----------------------------------------------------------------
        
        # Count exclamation marks
        exclamation_count = text.count('!')
        
        # 3+ exclamations = suspicious (fake reviews overuse them)
        if exclamation_count >= 3:
            suspicion += 0.15
        elif exclamation_count >= 5:
            suspicion += 0.25  # Very suspicious
        
        
        # ----------------------------------------------------------------
        # CHECK 2: ALL CAPS Usage
        # ----------------------------------------------------------------
        
        # Split into words
        words = text.split()
        
        # Count how many words are ALL CAPS
        caps_words = [w for w in words if w.isupper() and len(w) > 2]
        
        # If 20%+ words are caps = spam behavior
        if len(words) > 0:
            caps_ratio = len(caps_words) / len(words)
            if caps_ratio > 0.2:
                suspicion += 0.2
        
        
        # ----------------------------------------------------------------
        # CHECK 3: Word Repetition
        # ----------------------------------------------------------------
        
        # Check for repeated words (great great great)
        # Using regex: \b(\w+)\s+\1\b finds repeated words
        repeated = re.findall(r'\b(\w+)\s+\1\b', text.lower())
        
        if len(repeated) > 0:
            suspicion += 0.1 * len(repeated)  # Each repetition adds suspicion
        
        
        # ----------------------------------------------------------------
        # CHECK 4: Review Length
        # ----------------------------------------------------------------
        
        # Very short reviews often fake (< 10 words)
        if len(words) < 10:
            suspicion += 0.15
        
        # Suspiciously long with no substance also red flag
        elif len(words) > 200:
            suspicion += 0.1
        
        
        # ----------------------------------------------------------------
        # CHECK 5: Spam Keyword Matching
        # ----------------------------------------------------------------
        
        text_lower = text.lower()
        spam_count = 0
        
        # Count spam keywords present
        for keyword in self.SPAM_KEYWORDS:
            if keyword in text_lower:
                spam_count += 1
        
        # 3+ spam keywords = very suspicious
        if spam_count >= 3:
            suspicion += 0.2
        elif spam_count >= 2:
            suspicion += 0.1
        
        
        # ----------------------------------------------------------------
        # CALCULATE FINAL SCORE
        # ----------------------------------------------------------------
        
        # Subtract suspicion from neutral 0.5
        # Clamp between 0 and 1
        final_score = max(0.0, min(1.0, score - suspicion))
        
        # Confidence based on how many checks triggered
        # More triggers = more confident in judgment
        confidence = min(0.9, 0.5 + (suspicion * 0.8))
        
        return {
            "score": round(final_score, 4),
            "confidence": round(confidence, 4)
        }


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

"""
USAGE:

behavioral = BehavioralComponent()

# Suspicious review
result1 = behavioral.analyze("AMAZING!!! BEST PRODUCT EVER!!! BUY NOW!!!")
# Result: Low score (fake likely), high confidence

# Normal review  
result2 = behavioral.analyze("Good product. Works as expected. Delivery was fast.")
# Result: Higher score (real likely), moderate confidence
"""