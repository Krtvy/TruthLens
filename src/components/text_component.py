"""
Text analysis component using DistilBERT.
Analyzes review text for fake/real classification.
"""

# ============================================================================
# IMPORTS SECTION
# ============================================================================

# torch - PyTorch library for deep learning
# Kyun chahiye? DistilBERT PyTorch model hai, operations ke liye
import torch

# transformers - HuggingFace library
# DistilBertTokenizer - Text ko numbers mein convert karta hai
# DistilBertForSequenceClassification - Trained model
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# pathlib - File paths handle karne ke liye (cross-platform)
# Path class use karenge model folder dhoondhne ke liye
from pathlib import Path

# typing - Type hints ke liye
# Dict - Dictionary type hint
from typing import Dict

# BaseComponent - Humara abstract class jo inherit karenge
# components folder se import kar rahe (same package mein hai)
from .base import BaseComponent


# ============================================================================
# TEXT COMPONENT CLASS
# ============================================================================

class TextComponent(BaseComponent):
    """
    DistilBERT-based text analyzer for fake review detection.
    
    DESIGN PATTERN: Singleton
    Kyun? Model loading heavy operation hai (260MB), ek baar hi load karenge.
    Multiple instances banane pe memory waste hogi.
    
    FLOW:
    1. First time call -> Model load hoga, memory mein cache
    2. Next calls -> Same model reuse
    3. analyze() call -> Tokenize -> Predict -> Return score
    
    INHERITS: BaseComponent
    Matlab ye class "contract" follow karti hai - analyze() method implement karti hai
    """
    
    # ========================================================================
    # CLASS VARIABLES (Singleton Pattern)
    # ========================================================================
    
    # _instance - Class ka single instance store karega
    # None se start kyunki abhi koi instance nahi bana
    _instance = None
    
    # _model - DistilBERT model yahaan store hoga
    # None initially, pehli baar load hoga tab set hoga
    _model = None
    
    # _tokenizer - Text ko tokens mein convert karne ke liye
    # Ye bhi pehli baar hi load hoga
    _tokenizer = None
    
    # _device - CPU ya GPU, jahaan model run hoga
    # None initially, runtime pe set hoga
    _device = None
    
    
    # ========================================================================
    # SINGLETON IMPLEMENTATION
    # ========================================================================
    
    def __new__(cls):
        """
        Object creation control karta hai (Singleton pattern).
        
        KYUN __new__?
        - __init__ se pehle chalti hai
        - Object creation control kar sakte hain
        - Ensure karenge sirf ek instance bane
        
        FLOW:
        1. Check: Instance already exists?
        2. NO -> Create new, load model
        3. YES -> Return existing instance
        
        RETURN: TextComponent instance (same instance har baar)
        """
        
        # Agar instance already exist karta hai
        if cls._instance is None:
            # Nahi hai? Toh create karo
            # super().__new__(cls) - Parent class ka __new__ call
            # Ye actual object creation karta hai
            cls._instance = super().__new__(cls)
            
            # Ab model load karte hain (ek baar hi hoga)
            cls._load_model()
        
        # Existing instance return karo
        # Pehli baar - newly created
        # Baaki baar - cached instance
        return cls._instance
    
    
    # ========================================================================
    # MODEL LOADING (Private Method)
    # ========================================================================
    
    @classmethod
    def _load_model(cls):
        """
        DistilBERT model aur tokenizer load karta hai.
        
        @classmethod KYUN?
        - Class-level operation hai
        - Instance pe depend nahi karta
        - Class variables modify kar rahe (_model, _tokenizer)
        
        FLOW:
        1. Device set (CPU/GPU)
        2. Model path find
        3. Tokenizer load
        4. Model load
        5. Model ko device pe move
        6. Eval mode set
        
        ERROR HANDLING:
        Agar model load fail ho toh error clear dega
        """
        
        print("🔧 Loading DistilBERT model...")
        
        # --------------------------------------------------------------------
        # STEP 1: Device Configuration
        # --------------------------------------------------------------------
        
        # Check: CUDA (NVIDIA GPU) available hai?
        # torch.cuda.is_available() - True if GPU hai
        # Agar GPU hai toh use karo, warna CPU
        cls._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Device: {cls._device}")
        
        # Kyun GPU check? GPU pe 10x fast hota hai inference
        # Lekin production mein usually CPU hi hota (cost-effective)
        
        
        # --------------------------------------------------------------------
        # STEP 2: Model Path Setup
        # --------------------------------------------------------------------
        
        # __file__ - Current file ka path
        # Path(__file__) - pathlib object bana diya
        # .parent - Ek level upar (components/)
        # .parent - Aur ek level upar (src/)
        # .parent - Aur ek level upar (TruthLens/)
        project_root = Path(__file__).parent.parent.parent
        
        # project_root / "models" / "truthlens_model"
        # / operator se path join hota (OS-independent)
        model_path = project_root / "models" / "truthlens_model"
        
        print(f"   Model path: {model_path}")
        
        # Path check - exists karta hai ya nahi?
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        
        # --------------------------------------------------------------------
        # STEP 3: Tokenizer Load
        # --------------------------------------------------------------------
        
        # from_pretrained - HuggingFace ka method
        # Model folder se tokenizer load karta hai
        # str(model_path) - Path object ko string mein convert
        cls._tokenizer = DistilBertTokenizer.from_pretrained(str(model_path))
        print("   ✓ Tokenizer loaded")
        
        # Tokenizer kya karta?
        # "Great product!" -> [101, 2307, 4031, 999, 102]
        # Text ko numbers mein convert (model numbers samajhta hai)
        
        
        # --------------------------------------------------------------------
        # STEP 4: Model Load
        # --------------------------------------------------------------------
        
        # DistilBertForSequenceClassification - Classification ke liye model
        # from_pretrained - Trained weights load karta hai
        cls._model = DistilBertForSequenceClassification.from_pretrained(
            str(model_path)
        )
        print("   ✓ Model loaded")
        
        
        # --------------------------------------------------------------------
        # STEP 5: Model to Device
        # --------------------------------------------------------------------
        
        # .to(device) - Model ko CPU/GPU pe move karta hai
        # Agar GPU hai toh GPU pe, warna CPU pe
        cls._model.to(cls._device)
        
        
        # --------------------------------------------------------------------
        # STEP 6: Evaluation Mode
        # --------------------------------------------------------------------
        
        # .eval() - Model ko evaluation mode mein set
        # Training mode vs Eval mode:
        # - Training: Dropout active, batch norm updates
        # - Eval: Dropout off, batch norm frozen
        # Inference ke liye eval mode zaruri
        cls._model.eval()
        print("   ✓ Model ready for inference")
        
        print("✅ Model loaded successfully!\n")
    
    
    # ========================================================================
    # ANALYZE METHOD (Implements BaseComponent Contract)
    # ========================================================================
    
    def analyze(self, text: str) -> Dict[str, float]:
        """
        Review text ko analyze karke fake/real prediction deta hai.
        
        IMPLEMENTS: BaseComponent.analyze()
        Ye mandatory method hai jo base class ne define kiya tha
        
        INPUT:
        - text (str): Review text jo analyze karna hai
          Example: "Great product! Highly recommend!"
        
        OUTPUT:
        - Dict[str, float]: Score aur confidence
          {
              "score": 0.95,      # 0=fake, 1=real
              "confidence": 0.88  # Model kitna sure hai
          }
        
        FLOW:
        1. Text -> Tokenize (numbers mein convert)
        2. Tokens -> Model (prediction)
        3. Logits -> Probabilities (softmax)
        4. Probabilities -> Score & Confidence
        5. Return dictionary
        
        ERROR HANDLING:
        - Empty text -> Exception
        - Model not loaded -> Exception
        """
        
        # --------------------------------------------------------------------
        # VALIDATION
        # --------------------------------------------------------------------
        
        # Check: Text empty toh nahi?
        if not text or not text.strip():
            raise ValueError("Review text cannot be empty")
        
        # Check: Model loaded hai ya nahi?
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded. Call _load_model() first.")
        
        
        # --------------------------------------------------------------------
        # STEP 1: TOKENIZATION
        # --------------------------------------------------------------------
        
        # Tokenizer ko call karte hain with parameters:
        inputs = self._tokenizer(
            text,                    # Input text
            padding=True,            # Sequences ko same length banao
            truncation=True,         # Agar lambi hai toh cut karo
            max_length=128,          # Maximum 128 tokens (DistilBERT limit)
            return_tensors="pt"      # PyTorch tensors return karo ("pt" = PyTorch)
        )
        
        # Output kya milta?
        # {
        #     "input_ids": tensor([[101, 2307, 4031, 102, ...]]),
        #     "attention_mask": tensor([[1, 1, 1, 1, ...]])
        # }
        #
        # input_ids: Token numbers
        # attention_mask: Which tokens to attend (1) and which to ignore (0)
        
        
        # --------------------------------------------------------------------
        # STEP 2: MOVE TO DEVICE
        # --------------------------------------------------------------------
        
        # Inputs ko device (CPU/GPU) pe move karo
        # Dictionary comprehension use kar rahe
        # {key: value.to(device) for key, value in dict.items()}
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        
        # Kyun? Model aur data same device pe hone chahiye
        # GPU pe model hai toh input bhi GPU pe chahiye
        
        
        # --------------------------------------------------------------------
        # STEP 3: INFERENCE (Prediction)
        # --------------------------------------------------------------------
        
        # torch.no_grad() - Gradient calculation off
        # Kyun? Training nahi kar rahe, sirf inference
        # Memory save hoti hai, speed badhti hai
        with torch.no_grad():
            # Model ko inputs de rahe (**inputs unpacks dictionary)
            # outputs object mein model ka prediction hai
            outputs = self._model(**inputs)
            
            # outputs.logits - Raw model output (unnormalized scores)
            # Shape: [batch_size, num_classes]
            # Example: tensor([[-2.1, 3.4]]) 
            #          Index 0 = Fake score, Index 1 = Real score
            logits = outputs.logits
            
            # Softmax - Logits ko probabilities mein convert
            # Sum of probabilities = 1.0
            # dim=1 - Row-wise softmax (across classes)
            probabilities = torch.softmax(logits, dim=1)
        
        # Example:
        # logits:        [-2.1, 3.4]
        # probabilities: [0.05, 0.95]
        # Matlab 5% fake, 95% real
        
        
        # --------------------------------------------------------------------
        # STEP 4: EXTRACT RESULTS
        # --------------------------------------------------------------------
        
        # probabilities[0] - Pehla sample (batch size 1 hai)
        # .cpu() - GPU se CPU pe move (agar GPU pe hai)
        # .numpy() - PyTorch tensor ko numpy array mein convert
        probs = probabilities[0].cpu().numpy()
        
        # probs[0] - Index 0 = CG (Fake) probability
        # probs[1] - Index 1 = OR (Real) probability
        # float() - Numpy float ko Python float mein convert
        fake_prob = float(probs[0])
        real_prob = float(probs[1])
        
        
        # --------------------------------------------------------------------
        # STEP 5: DETERMINE FINAL PREDICTION
        # --------------------------------------------------------------------
        
        # Score calculate - Real probability hi score hai
        # 0.0 = Complete fake, 1.0 = Complete real
        score = real_prob
        
        # Confidence - Higher probability jo bhi ho
        # Model kitna confident hai apne decision pe
        confidence = max(fake_prob, real_prob)
        
        # Example:
        # fake_prob=0.05, real_prob=0.95
        # score = 0.95 (real ki taraf)
        # confidence = 0.95 (95% sure hai)
        
        
        # --------------------------------------------------------------------
        # STEP 6: RETURN RESULT
        # --------------------------------------------------------------------
        
        # Dictionary return kar rahe (BaseComponent contract ke according)
        return {
            "score": round(score, 4),           # 4 decimal places
            "confidence": round(confidence, 4)   # 4 decimal places
        }
        
        # Example output:
        # {
        #     "score": 0.9523,
        #     "confidence": 0.9523
        # }


# ============================================================================
# USAGE EXAMPLE (Comment mein)
# ============================================================================

"""
USAGE:

# Component create karo (singleton, pehli baar model load hoga)
text_analyzer = TextComponent()

# Review analyze karo
result = text_analyzer.analyze("Great product! Highly recommend!")

# Result:
# {
#     "score": 0.9523,      # 95% real
#     "confidence": 0.9523  # 95% confident
# }

# Dusri baar call karo (model reload nahi hoga, same instance)
analyzer2 = TextComponent()  # Same object as text_analyzer
result2 = analyzer2.analyze("This is amazing!!!")
"""