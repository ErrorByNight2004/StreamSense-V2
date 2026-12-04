import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Path as PathParam, Query
from fastapi.responses import JSONResponse

from streamsense.serving.recommendation_service import RecommendationService


PROJECT_ROOT = Path(__file__).resolve().parents[3]

service: Optional[RecommendationService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service

    service = RecommendationService(project_root=PROJECT_ROOT)
    app.state.recommendation_service = service

    yield

    app.state.recommendation_service = None
    service = None


app = FastAPI(
    title="StreamSense 2.0 API",
    description=(
        "Recommendation Intelligence and Product Decision Platform. "
        "Provides personalized movie recommendations, user summaries "
        "and catalogue information."
    ),
    version="2.1.0",
    lifespan=lifespan,
)


def get_service() -> RecommendationService:
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation service is not ready."
        )

    return service


def dataframe_to_records(frame: pd.DataFrame):
    """Convert Pandas output into JSON-safe records."""
    return json.loads(
        frame.to_json(
            orient="records",
            force_ascii=False
        )
    )


def series_to_record(series: pd.Series):
    """Convert a catalogue row into a JSON-safe dictionary."""
    frame = pd.DataFrame([series])
    return dataframe_to_records(frame)[0]


@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content={
            "error": "invalid_input",
            "detail": str(exc),
        },
    )


@app.get(
    "/health",
    tags=["System"],
    summary="Check API health",
)
def health_check():
    current_service = get_service()

    return {
        "status": "healthy",
        "service": "StreamSense Recommendation API",
        "version": app.version,
        "model": "Binary SVD32",
        "model_loaded": current_service.user_factors is not None,
        "users": len(current_service.user_ids),
        "movies": len(current_service.movie_ids),
    }


@app.get(
    "/recommendations/{user_id}",
    tags=["Recommendations"],
    summary="Get personalized movie recommendations",
)
def get_recommendations(
    user_id: int = PathParam(gt=0),
    k: int = Query(default=10, ge=1, le=100),
    exclude_seen: bool = Query(default=True),
    strategy: str = Query(
        default="svd32",
        regex="^(svd32|popularity)$",
    ),
):
    current_service = get_service()

    try:
        if strategy == "popularity" and user_id in current_service.user_index:
            seen = (
                current_service.seen_by_user.get(user_id, set())
                if exclude_seen else set()
            )
            recommendations = current_service._fallback_recommendations(
                k=k,
                exclude_movies=seen,
            )
            recommendations["requested_user_id"] = user_id
            recommendations = current_service._format_output(recommendations)
        else:
            recommendations = current_service.recommend(
                user_id=user_id,
                k=k,
                exclude_seen=exclude_seen,
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    records = dataframe_to_records(recommendations)

    strategy = (
        records[0]["recommendation_type"]
        if records
        else "no_recommendations"
    )

    return {
        "user_id": user_id,
        "count": len(records),
        "recommendation_strategy": strategy,
        "recommendations": records,
    }


@app.get(
    "/users/{user_id}/summary",
    tags=["Users"],
    summary="Get user rating history summary",
)
def get_user_summary(
    user_id: int = PathParam(gt=0),
):
    current_service = get_service()

    try:
        summary = current_service.get_user_summary(user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    return summary


@app.get(
    "/catalogue/{movie_id}",
    tags=["Catalogue"],
    summary="Get movie catalogue information",
)
def get_movie(
    movie_id: int = PathParam(gt=0),
):
    current_service = get_service()

    matches = current_service.catalogue[
        current_service.catalogue["movie_id"] == movie_id
    ]

    if matches.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Movie ID {movie_id} was not found.",
        )

    movie = series_to_record(matches.iloc[0])

    return {
        "movie": movie,
    }


@app.get(
    "/",
    tags=["System"],
    summary="API information",
)
def root():
    return {
        "application": "StreamSense 2.0",
        "description": "Recommendation Intelligence & Product Decision Platform",
        "version": app.version,
        "documentation": "/docs",
        "health": "/health",
    }
