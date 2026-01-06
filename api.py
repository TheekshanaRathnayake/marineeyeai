from fastapi import FastAPI, HTTPException, File, UploadFile, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from trajectory_predictor import VesselTrajectoryPredictor
import uvicorn
import pandas as pd
import numpy as np
import io
import json
import tempfile
import os


class PredictionRequest(BaseModel):

    vessel_number: str = Field(..., description="Vessel identifier")
    end_time: Optional[str] = Field(None, description="ISO format datetime for prediction point")
    n_iterations: int = Field(100, ge=10, le=500, description="MC dropout iterations")
    return_uncertainty: bool = Field(True, description="Include uncertainty estimates")
    
    @validator('end_time')
    def validate_datetime(cls, v):
        if v is not None:
            try:
                datetime.fromisoformat(v.replace('Z', '+00:00'))
            except ValueError:
                raise ValueError('Invalid datetime format. Use ISO format (e.g., 2024-12-26T12:00:00)')
        return v


class BatchPredictionRequest(BaseModel):

    vessel_numbers: List[str] = Field(..., description="List of vessel identifiers")
    end_time: Optional[str] = Field(None, description="ISO format datetime for prediction point")
    n_iterations: int = Field(100, ge=10, le=500)
    
    @validator('vessel_numbers')
    def validate_vessels(cls, v):
        if len(v) == 0:
            raise ValueError('At least one vessel number required')
        if len(v) > 50:
            raise ValueError('Maximum 50 vessels per batch request')
        return v


class VesselRangeQuery(BaseModel):

    vessel_number: str


class PredictionResponse(BaseModel):

    vessel: str
    cluster: int
    start_position: Dict[str, float]
    start_time: str
    predictions: List[Dict[str, Any]]
    summary: Dict[str, Any]


class ErrorResponse(BaseModel):

    error: str
    detail: Optional[str] = None
    vessel: Optional[str] = None


app = FastAPI(
    title="Vessel Trajectory Prediction API",
    description="AI-powered vessel trajectory prediction with uncertainty estimation",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor: Optional[VesselTrajectoryPredictor] = None
cached_df: Optional[pd.DataFrame] = None
dataset_loaded: bool = False

@app.on_event("startup")
async def startup_event():

    global predictor
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        predictor = VesselTrajectoryPredictor(models_dir=current_dir)
    except Exception as e:
        print(f" Failed to initialize predictor: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    print("Shutting down API...")

def format_prediction_response(prediction: Dict) -> Dict:

    if prediction is None:
        return None
    
    predictions_list = []
    for i in range(len(prediction['predicted_lat'])):
        pred_point = {
            'timestamp': prediction['predicted_times'][i].isoformat(),
            'latitude': float(prediction['predicted_lat'][i]),
            'longitude': float(prediction['predicted_lon'][i]),
            'uncertainty_km': float(prediction['uncertainty_km'][i]) 
                if prediction['uncertainty_km'] is not None else None
        }
        predictions_list.append(pred_point)
    
    return {
        'vessel': prediction['vessel'],
        'cluster': int(prediction['cluster']),
        'start_position': {
            'latitude': float(prediction['start_position'][0]),
            'longitude': float(prediction['start_position'][1])
        },
        'start_time': prediction['start_time'].isoformat(),
        'predictions': predictions_list,
        'summary': {
            'prediction_horizon': len(predictions_list),
            'final_position': {
                'latitude': float(prediction['predicted_lat'][-1]),
                'longitude': float(prediction['predicted_lon'][-1])
            },
            'final_time': prediction['predicted_times'][-1].isoformat(),
            'mean_uncertainty_km': float(np.mean(prediction['uncertainty_km'])) 
                if prediction['uncertainty_km'] is not None else None,
            'max_uncertainty_km': float(np.max(prediction['uncertainty_km'])) 
                if prediction['uncertainty_km'] is not None else None
        }
    }

@app.get("/", tags=["Health"])
async def root():

    return {
        "service": "Vessel Trajectory Prediction API",
        "status": "operational",
        "predictor_loaded": predictor is not None,
        "dataset_loaded": dataset_loaded,
        "version": "1.0.0"
    }

@app.get("/health", tags=["Health"])
async def health_check():

    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    
    return {
        "status": "healthy",
        "predictor": {
            "loaded": True,
            "clusters": list(predictor.models.keys()),
            "lookback": predictor.config.get('lookback'),
            "horizon": predictor.config.get('prediction_horizon')
        },
        "dataset": {
            "loaded": dataset_loaded,
            "records": len(cached_df) if cached_df is not None else 0,
            "vessels": cached_df['Vessel Number'].nunique() if cached_df is not None else 0
        }
    }
        
@app.post("/upload-dataset", tags=["Data Management"])
async def upload_dataset(file: UploadFile = File(...)):

    global cached_df, dataset_loaded
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        cached_df = predictor.preprocess_raw_data(df)
        dataset_loaded = True
        required_cols = ['Vessel Number', 'Latitude', 'Longitude', 'Created GPS Time']
        missing = set(required_cols) - set(cached_df.columns)
        
        if missing:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing required columns after preprocessing: {missing}"
            )
        
        return {
            "message": "Dataset uploaded and preprocessed successfully",
            "records": len(cached_df),
            "vessels": cached_df['Vessel Number'].nunique(),
            "vessel_list": cached_df['Vessel Number'].unique().tolist()[:10],
            "date_range": {
                "start": cached_df['Created GPS Time'].min().isoformat(),
                "end": cached_df['Created GPS Time'].max().isoformat()
            }
        }
        
    except KeyError as e:
        raise HTTPException(
            status_code=400, 
            detail=f"Column validation error: {str(e)}"
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error processing dataset: {str(e)}"
        )

@app.get("/vessels", tags=["Data Management"])
async def list_vessels():

    if not dataset_loaded or cached_df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded. Upload a dataset first.")
    
    vessels = []
    for vessel in cached_df['Vessel Number'].unique():
        vessel_df = cached_df[cached_df['Vessel Number'] == vessel]
        vessels.append({
            'vessel_number': vessel,
            'cluster': int(vessel_df.iloc[0]['Cluster']),
            'records': len(vessel_df),
            'date_range': {
                'start': vessel_df['Created GPS Time'].min().isoformat(),
                'end': vessel_df['Created GPS Time'].max().isoformat()
            }
        })
    
    return {
        "total_vessels": len(vessels),
        "vessels": vessels
    }

@app.get("/vessels/{vessel_number}/range", tags=["Validation"])
async def get_prediction_range(vessel_number: str):

    if not dataset_loaded or cached_df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded")
    
    earliest, latest = predictor.get_valid_prediction_range(cached_df, vessel_number)
    
    if earliest is None:
        raise HTTPException(
            status_code=404, 
            detail=f"Vessel {vessel_number} not found or insufficient data"
        )
    
    return {
        "vessel": vessel_number,
        "earliest_prediction_date": earliest.isoformat(),
        "latest_prediction_date": latest.isoformat(),
        "span_days": (latest - earliest).days,
        "lookback_required": predictor.config['lookback'],
        "message": "You can predict from any date within this range"
    }

@app.post("/predict", tags=["Predictions"], response_model=PredictionResponse)
async def predict_single(request: PredictionRequest):

    if not dataset_loaded or cached_df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded")
    
    try:
        prediction = predictor.safe_predict(
            cached_df,
            vessel_number=request.vessel_number,
            end_time=request.end_time,
            n_iterations=request.n_iterations,
            return_uncertainty=request.return_uncertainty
        )
        
        if prediction is None:
            raise HTTPException(
                status_code=400,
                detail=f"Prediction failed for vessel {request.vessel_number}. Check date range or vessel availability."
            )
        
        return format_prediction_response(prediction)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", tags=["Predictions"])
async def predict_batch(request: BatchPredictionRequest):
    
    if not dataset_loaded or cached_df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded")
    
    results = []
    
    for vessel in request.vessel_numbers:
        try:
            prediction = predictor.safe_predict(
                cached_df,
                vessel_number=vessel,
                end_time=request.end_time,
                n_iterations=request.n_iterations,
                return_uncertainty=True
            )
            
            if prediction:
                results.append({
                    'vessel': vessel,
                    'status': 'success',
                    'prediction': format_prediction_response(prediction)
                })
            else:
                results.append({
                    'vessel': vessel,
                    'status': 'failed',
                    'error': 'Prediction returned None'
                })
                
        except Exception as e:
            results.append({
                'vessel': vessel,
                'status': 'error',
                'error': str(e)
            })
    
    successful = sum(1 for r in results if r['status'] == 'success')
    
    return {
        'total_requested': len(request.vessel_numbers),
        'successful': successful,
        'failed': len(request.vessel_numbers) - successful,
        'results': results
    }

@app.get("/predict/{vessel_number}", tags=["Predictions"])
async def predict_vessel_simple(
    vessel_number: str,
    end_time: Optional[str] = Query(None, description="ISO format datetime"),
    n_iterations: int = Query(100, ge=10, le=500),
    format: str = Query('json', regex='^(json|csv|geojson)$')
):
    
    if not dataset_loaded or cached_df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded")
    
    try:
        prediction = predictor.safe_predict(
            cached_df,
            vessel_number=vessel_number,
            end_time=end_time,
            n_iterations=n_iterations,
            return_uncertainty=True
        )
        
        if prediction is None:
            raise HTTPException(status_code=400, detail="Prediction failed")
        
        if format == 'csv':
            df = predictor.export_prediction(prediction, format='dataframe')
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            
            return JSONResponse(
                content={'csv': csv_buffer.getvalue()},
                headers={'Content-Type': 'application/json'}
            )
        
        elif format == 'geojson':
            geojson = predictor.export_prediction(prediction, format='geojson')
            return geojson
        
        else:  
            return format_prediction_response(prediction)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/export/{vessel_number}", tags=["Export"])
async def export_prediction(
    vessel_number: str,
    format: str = Query('csv', regex='^(csv|geojson)$'),
    end_time: Optional[str] = None
):
    
    if not dataset_loaded or cached_df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded")
    
    try:
        prediction = predictor.safe_predict(
            cached_df,
            vessel_number=vessel_number,
            end_time=end_time,
            n_iterations=100,
            return_uncertainty=True
        )
        
        if prediction is None:
            raise HTTPException(status_code=400, detail="Prediction failed")
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix=f'.{format}') as tmp:
            if format == 'csv':
                df = predictor.export_prediction(prediction, format='dataframe')
                df.to_csv(tmp.name, index=False)
                media_type = 'text/csv'
            else: 
                geojson = predictor.export_prediction(prediction, format='geojson')
                json.dump(geojson, tmp)
                media_type = 'application/geo+json'
            
            return FileResponse(
                tmp.name,
                media_type=media_type,
                filename=f'prediction_{vessel_number}.{format}'
            )
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)