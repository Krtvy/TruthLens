"""
TruthLens API - Production-ready fake review detection service.
Uses ensemble of multiple analyzers for high accuracy.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import time
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Optional, List

# Setup path FIRST
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Then import our modules
from src.cache.redis_cache import RedisCache
from src.core.ensemble import EnsembleAnalyzer

# FastAPI imports
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, validator


# ============================================================================
# GLOBAL VARIABLES
# ============================================================================

# Ensemble analyzer instance (loaded at startup)
ensemble = None

# Cache instance (loaded at startup)
cache = None

# Server start time (for uptime tracking)
start_time = None


# ============================================================================
# PYDANTIC SCHEMAS (Request/Response Models)
# ============================================================================

class ReviewRequest(BaseModel):
    """
    Request schema for review analysis.
    
    VALIDATION:
    - review_text must be non-empty string
    - FastAPI automatically validates this
    """
    review_text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Review text to analyze"
    )


class ComponentBreakdown(BaseModel):
    """Individual component analysis results."""
    score: float = Field(..., ge=0.0, le=1.0, description="Component score (0=fake, 1=real)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Component confidence")
    weight: float = Field(..., ge=0.0, le=1.0, description="Component weight in ensemble")


class AnalysisBreakdown(BaseModel):
    """Detailed breakdown of all component analyses."""
    text: ComponentBreakdown
    behavioral: ComponentBreakdown
    graph: ComponentBreakdown


class PredictionResponse(BaseModel):
    """
    Response schema for prediction endpoint.
    
    FIELDS:
    - prediction: "fake" or "real"
    - confidence: How confident we are (0-1)
    - score: Raw score (0=fake, 1=real)
    - breakdown: Individual component results
    - processing_time_ms: Time taken for analysis
    """
    prediction: str = Field(..., description="Prediction: 'fake' or 'real'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence level")
    score: float = Field(..., ge=0.0, le=1.0, description="Raw score (0=fake, 1=real)")
    breakdown: AnalysisBreakdown = Field(..., description="Component-wise analysis")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class BatchReviewRequest(BaseModel):
    """
    Batch request schema for analyzing multiple reviews.
    
    VALIDATION:
    - reviews: Array of review texts
    - Max 100 reviews per batch (performance limit)
    - Each review: 1-5000 characters
    """
    reviews: List[str] = Field(
        ...,
        min_items=1,
        max_items=100,
        description="Array of review texts to analyze (max 100)"
    )
    
    @validator('reviews')
    def validate_reviews(cls, v):
        """Validate each review text in the batch."""
        if not v:
            raise ValueError("Reviews list cannot be empty")
        
        if len(v) > 100:
            raise ValueError("Maximum 100 reviews per batch")
        
        for idx, review in enumerate(v):
            if not review or not review.strip():
                raise ValueError(f"Review at index {idx} is empty")
            
            if len(review) > 5000:
                raise ValueError(f"Review at index {idx} exceeds 5000 characters")
        
        return v


class BatchPredictionResponse(BaseModel):
    """
    Batch response schema.
    
    FIELDS:
    - results: Array of predictions (same order as input)
    - total_reviews: Count of reviews processed
    - successful: Count of successful predictions
    - failed: Count of failed predictions
    - total_processing_time_ms: Total time taken
    - average_time_per_review_ms: Average per review
    - cache_hits: How many from cache
    """
    results: List[Optional[PredictionResponse]] = Field(..., description="Array of predictions")
    total_reviews: int = Field(..., description="Total reviews in batch")
    successful: int = Field(..., description="Successfully processed")
    failed: int = Field(..., description="Failed predictions")
    total_processing_time_ms: float = Field(..., description="Total processing time")
    average_time_per_review_ms: float = Field(..., description="Average time per review")
    cache_hits: int = Field(..., description="Number of cache hits")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    uptime_seconds: float
    ensemble_loaded: bool
    components: Dict[str, bool]


# ============================================================================
# LIFESPAN MANAGEMENT (Startup/Shutdown)
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages application lifecycle.
    
    STARTUP:
    - Initialize cache (Redis)
    - Initialize ensemble analyzer
    - Load all models (DistilBERT, etc.)
    - Set start time
    
    SHUTDOWN:
    - Clean up resources
    - Close Redis connection
    - Log shutdown
    """
    global ensemble, cache, start_time
    
    # ----------------------------------------------------------------
    # STARTUP
    # ----------------------------------------------------------------
    print("=" * 60)
    print("🚀 STARTING TRUTHLENS API")
    print("=" * 60)
    
    # Initialize Redis cache FIRST (optional, non-blocking)
    print("\n📦 Initializing Redis Cache...")
    try:
        cache = RedisCache(ttl=3600)  # 1 hour cache
        print("✅ Cache layer ready!\n")
    except Exception as e:
        print(f"⚠️  Cache initialization failed: {e}")
        print("   Continuing without cache...\n")
        cache = None
    
    # Initialize ensemble (loads all components including DistilBERT)
    print("📦 Initializing Ensemble Analyzer...")
    ensemble = EnsembleAnalyzer()
    
    # Record start time for uptime tracking
    start_time = time.time()
    
    print("\n" + "=" * 60)
    print("✅ TRUTHLENS API READY!")
    print("=" * 60)
    print(f"📍 Docs: http://localhost:8000/docs")
    print(f"📍 Health: http://localhost:8000/health")
    print(f"📍 Cache: {'Enabled' if cache and cache.health_check() else 'Disabled'}")
    print("=" * 60 + "\n")
    
    # Yield control to FastAPI
    yield
    
    # ----------------------------------------------------------------
    # SHUTDOWN
    # ----------------------------------------------------------------
    print("\n👋 Shutting down TruthLens API...")
    
    # Close Redis connection gracefully
    if cache and cache.client:
        cache.client.close()
        print("✓ Cache connection closed")
    
    print("✓ Cleanup complete\n")


# ============================================================================
# FASTAPI APP INITIALIZATION
# ============================================================================

app = FastAPI(
    title="TruthLens API",
    description="AI-Powered Fake Review Detection using Ensemble Analysis",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
def root():
    """Root endpoint - Basic info about API."""
    return {
        "message": "TruthLens API - AI-Powered Fake Review Detection",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Monitors API status and component health.
    """
    global ensemble, start_time
    
    # Calculate uptime
    current_uptime = time.time() - start_time if start_time else 0
    
    # Check component status
    components_status = {
        "text": ensemble is not None and ensemble.text_analyzer is not None,
        "behavioral": ensemble is not None and ensemble.behavioral_analyzer is not None,
        "graph": ensemble is not None and ensemble.graph_analyzer is not None
    }
    
    # Overall status
    is_healthy = ensemble is not None and all(components_status.values())
    
    return HealthResponse(
        status="healthy" if is_healthy else "degraded",
        uptime_seconds=round(current_uptime, 2),
        ensemble_loaded=ensemble is not None,
        components=components_status
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_review(request: ReviewRequest):
    """
    Main prediction endpoint - Analyzes single review with caching.
    
    Checks cache first, runs ensemble if cache miss.
    """
    global ensemble, cache
    
    # Check ensemble loaded
    if ensemble is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ensemble analyzer not initialized. Please wait..."
        )
    
    # ----------------------------------------------------------------
    # CACHE CHECK
    # ----------------------------------------------------------------
    
    if cache and cache.health_check():
        cached_result = cache.get(request.review_text)
        
        if cached_result:
            # Cache hit!
            breakdown = AnalysisBreakdown(
                text=ComponentBreakdown(**cached_result['breakdown']['text']),
                behavioral=ComponentBreakdown(**cached_result['breakdown']['behavioral']),
                graph=ComponentBreakdown(**cached_result['breakdown']['graph'])
            )
            
            response = PredictionResponse(
                prediction=cached_result['prediction'],
                confidence=cached_result['confidence'],
                score=cached_result['score'],
                breakdown=breakdown,
                processing_time_ms=cached_result.get('processing_time_ms', 0)
            )
            
            print(f"✓ Cache hit: {request.review_text[:50]}...")
            return response
    
    # ----------------------------------------------------------------
    # CACHE MISS - RUN ANALYSIS
    # ----------------------------------------------------------------
    
    try:
        # Run ensemble
        result = ensemble.analyze(request.review_text)
        
        # Convert to response
        breakdown = AnalysisBreakdown(
            text=ComponentBreakdown(**result['breakdown']['text']),
            behavioral=ComponentBreakdown(**result['breakdown']['behavioral']),
            graph=ComponentBreakdown(**result['breakdown']['graph'])
        )
        
        response = PredictionResponse(
            prediction=result['prediction'],
            confidence=result['confidence'],
            score=result['score'],
            breakdown=breakdown,
            processing_time_ms=result['processing_time_ms']
        )
        
        # Cache result
        if cache and cache.health_check():
            cache.set(request.review_text, result)
            print(f"✓ Cached: {request.review_text[:50]}...")
        
        return response
        
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ve)
        )
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}"
        )


@app.post("/batch_predict", response_model=BatchPredictionResponse)
async def batch_predict_reviews(request: BatchReviewRequest):
    """
    Batch prediction endpoint - Process multiple reviews efficiently.
    
    Cache-aware batch processing with error handling.
    """
    global ensemble, cache
    
    # Check ensemble loaded
    if ensemble is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ensemble analyzer not initialized. Please wait..."
        )
    
    # Start timing
    batch_start = time.time()
    
    # Stats tracking
    results = []
    successful_count = 0
    failed_count = 0
    cache_hit_count = 0
    
    # ----------------------------------------------------------------
    # PROCESS EACH REVIEW
    # ----------------------------------------------------------------
    
    for idx, review_text in enumerate(request.reviews):
        try:
            # Cache check
            if cache and cache.health_check():
                cached_result = cache.get(review_text)
                
                if cached_result:
                    # Cache hit!
                    cache_hit_count += 1
                    
                    breakdown = AnalysisBreakdown(
                        text=ComponentBreakdown(**cached_result['breakdown']['text']),
                        behavioral=ComponentBreakdown(**cached_result['breakdown']['behavioral']),
                        graph=ComponentBreakdown(**cached_result['breakdown']['graph'])
                    )
                    
                    result = PredictionResponse(
                        prediction=cached_result['prediction'],
                        confidence=cached_result['confidence'],
                        score=cached_result['score'],
                        breakdown=breakdown,
                        processing_time_ms=cached_result.get('processing_time_ms', 0)
                    )
                    
                    results.append(result)
                    successful_count += 1
                    
                    print(f"  [{idx+1}/{len(request.reviews)}] Cache hit: {review_text[:40]}...")
                    continue
            
            # Cache miss - run ensemble
            ensemble_result = ensemble.analyze(review_text)
            
            # Convert to response
            breakdown = AnalysisBreakdown(
                text=ComponentBreakdown(**ensemble_result['breakdown']['text']),
                behavioral=ComponentBreakdown(**ensemble_result['breakdown']['behavioral']),
                graph=ComponentBreakdown(**ensemble_result['breakdown']['graph'])
            )
            
            result = PredictionResponse(
                prediction=ensemble_result['prediction'],
                confidence=ensemble_result['confidence'],
                score=ensemble_result['score'],
                breakdown=breakdown,
                processing_time_ms=ensemble_result['processing_time_ms']
            )
            
            # Cache for future
            if cache and cache.health_check():
                cache.set(review_text, ensemble_result)
            
            results.append(result)
            successful_count += 1
            
            print(f"  [{idx+1}/{len(request.reviews)}] Processed: {review_text[:40]}...")
            
        except Exception as e:
            # Individual failure - don't break batch
            print(f"  [{idx+1}/{len(request.reviews)}] ❌ Failed: {str(e)}")
            failed_count += 1
            results.append(None)
    
    # ----------------------------------------------------------------
    # CALCULATE STATS
    # ----------------------------------------------------------------
    
    batch_end = time.time()
    total_time_ms = (batch_end - batch_start) * 1000
    avg_time = total_time_ms / successful_count if successful_count > 0 else 0
    
    print(f"\n✓ Batch complete: {successful_count}/{len(request.reviews)} successful")
    print(f"  Cache hits: {cache_hit_count}")
    print(f"  Total time: {total_time_ms:.2f}ms")
    print(f"  Avg per review: {avg_time:.2f}ms\n")
    
    return BatchPredictionResponse(
        results=results,
        total_reviews=len(request.reviews),
        successful=successful_count,
        failed=failed_count,
        total_processing_time_ms=round(total_time_ms, 2),
        average_time_per_review_ms=round(avg_time, 2),
        cache_hits=cache_hit_count
    )


@app.get("/weights")
async def get_ensemble_weights():
    """Returns current ensemble component weights."""
    global ensemble
    
    if ensemble is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ensemble not initialized"
        )
    
    return ensemble.get_component_weights()


@app.get("/cache/stats")
async def get_cache_stats():
    """Returns cache statistics."""
    global cache
    
    if cache is None:
        return {
            "status": "unavailable",
            "message": "Cache not initialized"
        }
    
    return cache.get_stats()


@app.delete("/cache/clear")
async def clear_cache():
    """Clear all cached predictions."""
    global cache
    
    if cache is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cache not available"
        )
    
    success = cache.clear_all()
    
    if success:
        return {
            "status": "success",
            "message": "Cache cleared successfully"
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to clear cache"
        )


# ============================================================================
# SERVER STARTUP
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )