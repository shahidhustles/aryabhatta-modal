from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import os
from typing import Optional

app = FastAPI(
    title="Aryabhata API",
    description="Frontend API for Aryabhata - Mathematics & Physics AI Assistant",
    version="1.0.0",
)

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for request/response
class QueryRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 600
    temperature: Optional[float] = 0.3


class QueryResponse(BaseModel):
    response: str
    status: str = "success"


class ErrorResponse(BaseModel):
    error: str
    status: str = "error"


# Your Modal endpoint URL
MODAL_ENDPOINT_URL = "https://shahidhustles--aryabhata-app-aryabhata-endpoint.modal.run"


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Aryabhata API is running", "status": "healthy"}


@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "service": "Aryabhata Frontend API",
        "version": "1.0.0",
    }


@app.post("/query", response_model=QueryResponse)
async def query_aryabhata(request: QueryRequest):
    """
    Send a query to Aryabhata model

    - **prompt**: The math/physics question or prompt to send to the AI model
    - **max_tokens**: Maximum number of tokens to generate (optional, default: 600)
    - **temperature**: Sampling temperature for creativity (optional, default: 0.3)
    """
    try:
        # Prepare the payload for Modal endpoint
        modal_payload = {"prompt": request.prompt}

        # Make request to Modal endpoint (10 minute timeout for H100 cold starts)
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(
                MODAL_ENDPOINT_URL,
                json=modal_payload,
                headers={"Content-Type": "application/json"},
            )

            if response.status_code == 200:
                result = response.json()
                return QueryResponse(response=result.get("response", ""))
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Modal endpoint error: {response.text}",
                )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Request timeout - the Aryabhata model is initializing (first request can take 1-2 minutes on H100). Please try again in a moment.",
        )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503, detail=f"Failed to connect to Aryabhata model: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/solve", response_model=QueryResponse)
async def solve_problem(request: QueryRequest):
    """
    Solve a math or physics problem with Aryabhata
    Formats the prompt for better problem-solving context
    """
    try:
        # Add problem-solving context to the prompt
        formatted_prompt = f"You are Aryabhata, an expert in mathematics and physics. Please solve the following problem step by step:\n\nProblem: {request.prompt}\n\nSolution:"

        modal_payload = {"prompt": formatted_prompt}

        # Make request to Modal endpoint (10 minute timeout for H100 cold starts)
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(
                MODAL_ENDPOINT_URL,
                json=modal_payload,
                headers={"Content-Type": "application/json"},
            )

            if response.status_code == 200:
                result = response.json()
                # Clean up the response by removing the original prompt if it's included
                ai_response = result.get("response", "")
                if formatted_prompt in ai_response:
                    ai_response = ai_response.replace(formatted_prompt, "").strip()

                return QueryResponse(response=ai_response)
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Modal endpoint error: {response.text}",
                )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Request timeout - the Aryabhata model is initializing (first request can take 1-2 minutes on H100). Please try again in a moment.",
        )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503, detail=f"Failed to connect to Aryabhata model: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/explain", response_model=QueryResponse)
async def explain_concept(request: QueryRequest):
    """
    Get an explanation of a mathematical or physics concept
    """
    try:
        # Add explanation context to the prompt
        formatted_prompt = f"You are Aryabhata, an expert teacher in mathematics and physics. Please explain the following concept clearly and provide examples:\n\nConcept: {request.prompt}\n\nExplanation:"

        modal_payload = {"prompt": formatted_prompt}

        # Make request to Modal endpoint
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(
                MODAL_ENDPOINT_URL,
                json=modal_payload,
                headers={"Content-Type": "application/json"},
            )

            if response.status_code == 200:
                result = response.json()
                # Clean up the response
                ai_response = result.get("response", "")
                if formatted_prompt in ai_response:
                    ai_response = ai_response.replace(formatted_prompt, "").strip()

                return QueryResponse(response=ai_response)
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Modal endpoint error: {response.text}",
                )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Request timeout - the Aryabhata model is initializing. Please try again in a moment.",
        )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503, detail=f"Failed to connect to Aryabhata model: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
