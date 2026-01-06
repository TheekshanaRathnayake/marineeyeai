import pandas as pd
import numpy as np
import pickle
import warnings
from datetime import timedelta
import tensorflow as tf
from tensorflow import keras
import os   
import random

warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=UserWarning, module='h5py')

def set_global_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

class VesselTrajectoryPredictor:
    
    def __init__(self, models_dir='.'):

        self.models_dir = models_dir
        self.models = {}
        self.scalers = {}
        self.config = {}
        self.calibration_factors = {}
        self.vessel_clusters = {}
        
        self._load_artifacts()
        
    def _load_artifacts(self):

        config_path = os.path.join(self.models_dir, 'preprocessing_config.pkl')
        scalers_path = os.path.join(self.models_dir, 'scalers_per_cluster.pkl')
        cal_path = os.path.join(self.models_dir, 'calibration_factors.pkl')
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        if not os.path.exists(scalers_path):
            raise FileNotFoundError(f"Scalers file not found: {scalers_path}")
        if not os.path.exists(cal_path):
            raise FileNotFoundError(f"Calibration file not found: {cal_path}")
        
        with open(config_path, 'rb') as f:
            self.config = pickle.load(f)
        expected = self.config.get('feature_cols')

        if not isinstance(expected, list) or len(expected) == 0:
            raise ValueError("Invalid feature_cols in preprocessing_config.pkl")
        
        with open(scalers_path, 'rb') as f:
            self.scalers = pickle.load(f)
        
        with open(cal_path, 'rb') as f:
            self.calibration_factors = pickle.load(f)

        for cid, cal in self.calibration_factors.items():
            cal = np.asarray(cal, dtype=np.float32)

            if cal.ndim == 0:
                self.calibration_factors[cid] = np.full(self.config['prediction_horizon'], cal, dtype=np.float32)
            elif cal.ndim == 1:
                if len(cal) != self.config['prediction_horizon']:
                    raise ValueError(
                        f"Calibration factor length mismatch for cluster {cid}: "
                        f"{len(cal)} vs horizon {self.config['prediction_horizon']}"
                    )
                
                self.calibration_factors[cid] = cal

            else:
                raise ValueError(f"Invalid calibration factor shape for cluster {cid}")

        if 'vessel_clusters' not in self.config:
            raise KeyError("vessel_clusters missing from preprocessing_config.pkl")

        self.vessel_clusters = self.config['vessel_clusters']
        
        for cluster_id in sorted(set(self.vessel_clusters.values())):
            model_path = os.path.join(self.models_dir, f'final_model_cluster_{cluster_id}.keras')
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            self.models[cluster_id] = keras.models.load_model(model_path, compile=False)
        

    def preprocess_raw_data(self, df):

        df = df.copy()
        df = self._normalize_column_names(df)

        if df['Latitude'].dtype == 'object' or df['Longitude'].dtype == 'object':
            lat_has_dms = df['Latitude'].astype(str).str.contains('°|\'|"', na=False).any()
            lon_has_dms = df['Longitude'].astype(str).str.contains('°|\'|"', na=False).any()
            
            if lat_has_dms or lon_has_dms:
                df['Latitude'] = df['Latitude'].apply(self._dms_to_decimal)
                df['Longitude'] = df['Longitude'].apply(self._dms_to_decimal)
            else:
                df['Latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
                df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
        
        else:
            df['Latitude'] = df['Latitude'].astype(float)
            df['Longitude'] = df['Longitude'].astype(float)
        
        try:
            df['Created GPS Time'] = pd.to_datetime(df['Created GPS Time'], format='%d/%m/%Y, %H:%M:%S')
        except Exception:
            df['Created GPS Time'] = pd.to_datetime(df['Created GPS Time'])

        df = df[(df['Latitude'].between(-10, 15)) & (df['Longitude'].between(70, 100))]
        df = df.sort_values(['Vessel Number', 'Created GPS Time']).reset_index(drop=True)

        if 'Event' in df.columns:
            df = df[df['Event'] != 'Brute Force Reset']
        
        df['Speed'] = df.groupby('Vessel Number')['Speed'].transform(lambda x: x.fillna(method='ffill').fillna(0))
        df['Bearing'] = df.groupby('Vessel Number')['Bearing'].transform(lambda x: x.fillna(method='ffill').fillna(method='bfill'))
        df['Bearing_rad'] = np.radians(df['Bearing'])
        df['Bearing_sin'] = np.sin(df['Bearing_rad'])
        df['Bearing_cos'] = np.cos(df['Bearing_rad'])
        df['Hour'] = df['Created GPS Time'].dt.hour
        df['DayOfWeek'] = df['Created GPS Time'].dt.dayofweek
        df['DayOfMonth'] = df['Created GPS Time'].dt.day
        df['Month'] = df['Created GPS Time'].dt.month
        df['Delta_Time_Hours'] = (df['Created GPS Time'] - df.groupby('Vessel Number')['Created GPS Time'].shift(1)).dt.total_seconds() / 3600
        df['Valid_Interval'] = df['Delta_Time_Hours'].between(2, 6)
        delta_lat = df['Latitude'] - df.groupby('Vessel Number')['Latitude'].shift(1)
        delta_lon = df['Longitude'] - df.groupby('Vessel Number')['Longitude'].shift(1)
        df.loc[df['Delta_Time_Hours'] == 0, 'Delta_Time_Hours'] = np.nan
        df['Delta_Latitude_Per_Hour'] = delta_lat / df['Delta_Time_Hours']
        df['Delta_Longitude_Per_Hour'] = delta_lon / df['Delta_Time_Hours']
        df.loc[~df['Valid_Interval'], ['Delta_Latitude_Per_Hour', 'Delta_Longitude_Per_Hour']] = np.nan
        df.loc[df.groupby('Vessel Number').head(1).index, ['Delta_Latitude_Per_Hour', 'Delta_Longitude_Per_Hour']] = np.nan
        df['Velocity_North'] = df['Speed'] * np.cos(np.radians(df['Bearing']))
        df['Velocity_East'] = df['Speed'] * np.sin(np.radians(df['Bearing']))
        df['Speed_Rolling_Mean_12h'] = df.groupby('Vessel Number')['Speed'].transform(lambda x: x.rolling(window=3, min_periods=1).mean())
        df['Cluster'] = df['Vessel Number'].map(self.vessel_clusters)
        unknown_vessels = df[df['Cluster'].isna()]['Vessel Number'].unique()

        if len(unknown_vessels) > 0:
            raise ValueError(
                f"Unknown vessels encountered: {unknown_vessels.tolist()}. "
                "Model cannot infer cluster for unseen vessels."
            )

        df.drop(columns=['Bearing_rad'], inplace=True)
        
        return df
    
    def _dms_to_decimal(self, dms_str):
        
        parts = dms_str.replace('°', ' ').replace("'", ' ').replace('"', ' ').split()
        degrees = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2])
        direction = parts[3]
        decimal = degrees + minutes/60 + seconds/3600
        if direction in ['S', 'W']:
            decimal = -decimal
        return decimal
    
    def _normalize_column_names(self, df):

        canonical = {
            'IMULA': 'Vessel Number',
            'Create Date (UTC)': 'Created GPS Time',
            'Speed (kts)': 'Speed',
            'Bearing (°)': 'Bearing',
            'Bearing (Â°)': 'Bearing',
            'Message Type': 'Event',
        }
        existing_map = {c.lower(): c for c in df.columns}
        rename_map = {}

        for alias, canon in canonical.items():
            alias_lower = alias.lower()
            
            if alias_lower in existing_map:
                rename_map[existing_map[alias_lower]] = canon

        if rename_map:
            df = df.rename(columns=rename_map)

        required = ['Vessel Number', 'Latitude', 'Longitude', 'Created GPS Time', 'Speed', 'Bearing']
        missing = [c for c in required if c not in df.columns]
        
        if missing:
            core_missing = [c for c in ['Vessel Number', 'Latitude', 'Longitude', 'Created GPS Time'] if c not in df.columns]
            
            if core_missing:
                raise KeyError(f"Missing required core columns after normalization: {core_missing}")
        
        return df
    
    def prepare_sequence(self, df, vessel_number, end_time=None, verbose=True):
        
        if vessel_number not in df['Vessel Number'].values:
            raise ValueError(f"Vessel {vessel_number} not found in data")
        
        vessel_df = df[df['Vessel Number'] == vessel_number].copy()
        
        if vessel_df['Cluster'].isna().all():
            raise ValueError(
                f"Vessel {vessel_number} has no cluster assignment. "
                f"Known vessels: {list(self.vessel_clusters.keys())}"
            )
        
        if end_time is not None:
            vessel_df = vessel_df[vessel_df['Created GPS Time'] <= end_time]
        
        if len(vessel_df) < self.config['lookback']:
            raise ValueError(
                f"Insufficient data for {vessel_number}: need {self.config['lookback']} timesteps, "
                f"got {len(vessel_df)}"
            )
        
        recent_data = vessel_df.tail(self.config['lookback']).copy()
        cluster_id = int(recent_data.iloc[0]['Cluster'])
        recent_data['Delta_Time_Hours'] = (recent_data['Delta_Time_Hours'].fillna(method='ffill').fillna(np.median(recent_data['Delta_Time_Hours'].dropna())))
        scale_cols = [c for c in self.config['feature_cols'] if c not in ['Bearing_sin', 'Bearing_cos', 'Delta_Time_Hours', 'Latitude', 'Longitude']]
        scaled_data = recent_data[scale_cols].copy()
        scaled_data = scaled_data.fillna(method='ffill').fillna(0)  
        recent_data[scale_cols] = self.scalers[cluster_id].transform(scaled_data)
        missing = set(self.config['feature_cols']) - set(recent_data.columns)
        
        if missing:
            raise KeyError(f"Missing required features: {missing}")
        
        last_row = recent_data.iloc[-1]
        recent_data = recent_data[self.config['feature_cols']]
        X = recent_data[self.config['feature_cols']].values
        
        if np.isnan(X).any():
            nan_features = []
            
            for i, col in enumerate(self.config['feature_cols']):
                nan_count = np.isnan(X[:, i]).sum()
                
                if col == 'Delta_Time_Hours':
                    if nan_count > 1: 
                        nan_features.append(f"{col}: {nan_count} (expected ≤1)")
                
                else:
                    if nan_count > 0:  
                        nan_features.append(f"{col}: {nan_count}")
            
            if nan_features: 
                print(f" Warning: Unexpected NaN values found in features for {vessel_number}")
                print(f"  NaN count per feature:")
                
                for feat in nan_features:
                    print(f"    {feat}")
            
            X = np.nan_to_num(X, nan=0.0)
        
        X = X.reshape(1, self.config['lookback'], len(self.config['feature_cols']))
        recent_dt = recent_data['Delta_Time_Hours'].dropna().values

        if len(recent_dt) == 0:
            raise ValueError("No valid Delta_Time_Hours available")

        median_dt = np.median(recent_dt)
        future_dt = np.full(self.config['prediction_horizon'], np.clip(median_dt, 2.0, 6.0), dtype=np.float32)
        metadata = {
            'vessel': vessel_number,
            'cluster': cluster_id,
            'last_lat': last_row['Latitude'],
            'last_lon': last_row['Longitude'],
            'last_time': last_row['Created GPS Time'],
            'last_speed': last_row['Speed'],
            'last_bearing': last_row['Bearing'],
            'future_delta_time': future_dt.astype(np.float32)
        }
        
        return X, metadata
    
    def predict_with_uncertainty(self, X, cluster_id, n_iterations=100):
        
        model = self.models[cluster_id]
        predictions = []
        
        for _ in range(n_iterations):
            y_pred = model(X, training=True) 
            predictions.append(y_pred.numpy())
        
        predictions = np.array(predictions)
        delta_pred_mean = predictions.mean(axis=0)[0]
        delta_pred_std = predictions.std(axis=0)[0] 
        cal = self.calibration_factors.get(cluster_id)

        if cal is not None:
            delta_pred_std *= cal[:, None]  

        return delta_pred_mean, delta_pred_std
    
    def reconstruct_trajectory(self, last_lat, last_lon, deltas, delta_t):
        
        lat, lon = [last_lat], [last_lon]
        
        for i in range(len(deltas)):
            lat.append(lat[-1] + deltas[i, 0] * delta_t[i])
            lon.append(lon[-1] + deltas[i, 1] * delta_t[i])
        
        return np.array(lat[1:]), np.array(lon[1:])
    
    def predict_trajectory(self, df, vessel_number, end_time=None, n_iterations=100, return_uncertainty=True):
        
        assert 'Bearing_sin' in df.columns, "predict_trajectory expects preprocessed input"
        
        try:
            X, metadata = self.prepare_sequence(df, vessel_number, end_time)
        except ValueError as e:
            print(f" Error preparing sequence: {e}")
            return None
        
        try:
            if return_uncertainty:
                delta_pred, delta_std = self.predict_with_uncertainty(X, metadata['cluster'], n_iterations)
            else:
                model = self.models[metadata['cluster']]
                delta_pred = model.predict(X, verbose=0)[0]
                delta_std = None
        except Exception as e:
            print(f" Error making prediction: {e}")
            return None
        
        lat_pred, lon_pred = self.reconstruct_trajectory(metadata['last_lat'], metadata['last_lon'], delta_pred, metadata['future_delta_time'])
        pred_times = [metadata['last_time'] + timedelta(hours=float(h)) for h in np.cumsum(metadata['future_delta_time'])]
        uncertainty_km = None

        if delta_std is not None:
            lat_centers = lat_pred.copy()  
            lat_var = (delta_std[:, 0] * metadata['future_delta_time'] * 111.0) ** 2
            lon_var = (delta_std[:, 1] * metadata['future_delta_time'] * 111.0 * np.cos(np.radians(lat_centers))) ** 2
            uncertainty_km = np.sqrt(np.cumsum(lat_var + lon_var))
        
        return {
            'vessel': vessel_number,
            'cluster': metadata['cluster'],
            'start_position': (metadata['last_lat'], metadata['last_lon']),
            'start_time': metadata['last_time'],
            'predicted_lat': lat_pred,
            'predicted_lon': lon_pred,
            'predicted_times': pred_times,
            'delta_predictions': delta_pred,
            'delta_std': delta_std,
            'uncertainty_km': uncertainty_km,
            'metadata': metadata
        }
    

    def get_valid_prediction_range(self, df, vessel_number):
        
        if 'Bearing_sin' not in df.columns:
            df = self.preprocess_raw_data(df)
        
        if vessel_number not in df['Vessel Number'].values:
            print(f" Vessel {vessel_number} not found in data")
            return None, None
        
        vessel_df = df[df['Vessel Number'] == vessel_number].sort_values('Created GPS Time')
        
        if len(vessel_df) < self.config['lookback']:
            print(f" Insufficient data: need {self.config['lookback']} timesteps, got {len(vessel_df)}")
            return None, None
        
        earliest_date = vessel_df.iloc[self.config['lookback'] - 1]['Created GPS Time']
        latest_date = vessel_df.iloc[-1]['Created GPS Time']
        
        return earliest_date, latest_date
    
    def safe_predict(self, df, vessel_number, end_time=None, n_iterations=100, return_uncertainty=True):
        
        earliest, latest = self.get_valid_prediction_range(df, vessel_number)
        
        if earliest is None or latest is None:
            return None
        
        if end_time is not None:
            end_time = pd.to_datetime(end_time)
            
            if end_time < earliest:
                print(f" Date {end_time} too early.")
                print(f"  Earliest valid date: {earliest}")
                print(f"  Need {self.config['lookback']} timesteps of historical data before prediction point")
                return None
            
            if end_time > latest:
                print(f" Date {end_time} is beyond available data.")
                print(f"  Latest available: {latest}")
                print(f"  Cannot predict from future dates where no data exists")
                return None
                    
        else:
            end_time = latest

        if 'Bearing_sin' not in df.columns:
            df = self.preprocess_raw_data(df)
        
        return self.predict_trajectory(df, vessel_number, end_time=end_time, n_iterations=n_iterations, return_uncertainty=return_uncertainty)
    
    def batch_predict(self, df, vessel_numbers=None, n_iterations=100):
        
        if 'Bearing_sin' not in df.columns:
            df = self.preprocess_raw_data(df)
        
        if vessel_numbers is None:
            vessel_numbers = df['Vessel Number'].unique()
        
        results = {}
        
        for vessel in vessel_numbers:
            try:
                result = self.predict_trajectory(
                    df, vessel, 
                    n_iterations=n_iterations,
                    return_uncertainty=True
                )
                results[vessel] = result
            
            except Exception as e:
                print(f" Error predicting for {vessel}: {e}")
                results[vessel] = None
        
        return results
    
    def export_prediction(self, prediction, format='dataframe'):
        
        if prediction is None:
            print(" Cannot export None prediction")
            return None
        
        if format == 'dataframe':
            df = pd.DataFrame({
                'vessel': prediction['vessel'],
                'time': prediction['predicted_times'],
                'latitude': prediction['predicted_lat'],
                'longitude': prediction['predicted_lon'],
                'uncertainty_km': prediction['uncertainty_km'] if prediction['uncertainty_km'] is not None else np.nan
            })

            return df
        
        elif format == 'geojson':
            features = []
            
            for i in range(len(prediction['predicted_lat'])):
                feature = {
                    'type': 'Feature',
                    'geometry': {
                        'type': 'Point',
                        'coordinates': [
                            float(prediction['predicted_lon'][i]),
                            float(prediction['predicted_lat'][i])
                        ]
                    },
                    'properties': {
                        'vessel': prediction['vessel'],
                        'time': prediction['predicted_times'][i].isoformat(),
                        'uncertainty_km': float(prediction['uncertainty_km'][i]) if prediction['uncertainty_km'] is not None else None
                    }
                }
                features.append(feature)
            
            return {
                'type': 'FeatureCollection',
                'features': features
            }
        
        else: 
            return prediction