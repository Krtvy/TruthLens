"""
Base component class for TruthLens analyzers.
All analysis components must inherit from this.
"""
from abc import ABC, abstractmethod
from typing import Dict
 
class BaseComponent(ABC):
  @abstractmethod
  def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze the given review text.
        
        Args:
            text (str): The review text to analyze
            
        Returns:
            Dict[str, float]: Dictionary containing:
                - 'score': Float between 0 (fake) and 1 (real)
                - 'confidence': Model confidence (0 to 1)
        """
        pass
  