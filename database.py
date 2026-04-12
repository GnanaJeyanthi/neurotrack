from pymongo import MongoClient
from datetime import datetime
import streamlit as st

class DatabaseManager:
    def __init__(self, uri="mongodb://localhost:27017/"):
        self.client = MongoClient(uri)
        self.db = self.client['neurological_health_db']
        self.collection = self.db['predictions']

    def save_prediction(self, data):
        """
        Saves prediction data to MongoDB.
        data format: {heart_rate, hrv, motion, stress_level, prediction, risk_level}
        """
        data['timestamp'] = datetime.now()
        try:
            result = self.collection.insert_one(data)
            return result.inserted_id
        except Exception as e:
            st.error(f"MongoDB Error: {e}")
            return None

    def get_history(self, limit=10, start_date=None, end_date=None):
        """
        Fetches prediction history with optional date filtering.
        """
        query = {}
        if start_date and end_date:
            # MongoDB expects datetime objects for comparison
            query['timestamp'] = {
                "$gte": datetime.combine(start_date, datetime.min.time()),
                "$lte": datetime.combine(end_date, datetime.max.time())
            }
            
        try:
            return list(self.collection.find(query).sort("timestamp", -1).limit(limit))
        except Exception as e:
            return []

    def get_baseline(self):
        """
        Calculates average baseline values for all parameters.
        """
        try:
            pipeline = [
                {
                    "$group": {
                        "_id": None,
                        "avg_hr": {"$avg": "$heart_rate"},
                        "avg_hrv": {"$avg": "$hrv"},
                        "avg_motion": {"$avg": "$motion"},
                        "avg_stress": {"$avg": "$stress_level"}
                    }
                }
            ]
            result = list(self.collection.aggregate(pipeline))
            if result:
                return result[0]
            return None
        except Exception:
            return None

    def get_last_record(self):
        """
        Retrieves the very last record for pattern detection.
        """
        try:
            return self.collection.find_one(sort=[("timestamp", -1)])
        except Exception:
            return None

# Singleton instance
db_manager = DatabaseManager()
