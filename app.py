#!/usr/bin/env python3
"""
Databricks Functions Web Application
A modern web application that integrates with Databricks functions and APIs
"""

import os
import json
import requests
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from datetime import datetime
# import pandas as pd  # Optional: uncomment if you have pandas installed
# import numpy as np   # Optional: uncomment if you have numpy installed
from werkzeug.exceptions import BadRequest
import logging
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load configuration
config = Config()
app.config.from_object(config)

# Databricks configuration from environment or config
DATABRICKS_HOST = os.environ.get('DATABRICKS_HOST') or config.DATABRICKS_HOST
DATABRICKS_TOKEN = os.environ.get('DATABRICKS_TOKEN') or config.DATABRICKS_TOKEN
DATABRICKS_CLUSTER_ID = os.environ.get('DATABRICKS_CLUSTER_ID') or config.DATABRICKS_CLUSTER_ID

class DatabricksClient:
    """Client for interacting with Databricks REST API"""
    
    def __init__(self, host, token):
        self.host = host.rstrip('/') if host else None
        self.token = token
        self.headers = {
            'Authorization': f'Bearer {token}' if token else '',
            'Content-Type': 'application/json'
        }
        self.is_configured = bool(host and token)
    
    def execute_sql(self, sql_query):
        """Execute SQL query using Databricks SQL API"""
        if not self.is_configured:
            return {"error": "Databricks not configured. Running in demo mode."}
        
        url = f"{self.host}/api/2.0/sql/statements"
        
        payload = {
            "statement": sql_query,
            "warehouse_id": DATABRICKS_CLUSTER_ID,
            "format": "JSON_ARRAY"
        }
        
        try:
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error executing SQL: {e}")
            return {"error": str(e)}
    
    def list_tables(self, catalog="main", schema="default"):
        """List tables in a specific catalog and schema"""
        if not self.is_configured:
            # Return demo data
            return {
                "result": {
                    "data": [
                        {"tableName": "customers", "database": "main", "isTemporary": False},
                        {"tableName": "orders", "database": "main", "isTemporary": False},
                        {"tableName": "products", "database": "main", "isTemporary": False}
                    ]
                }
            }
        sql_query = f"SHOW TABLES IN {catalog}.{schema}"
        return self.execute_sql(sql_query)
    
    def get_table_info(self, table_name, catalog="main", schema="default"):
        """Get information about a specific table"""
        sql_query = f"DESCRIBE TABLE {catalog}.{schema}.{table_name}"
        return self.execute_sql(sql_query)
    
    def run_function(self, function_name, *args):
        """Execute a Databricks function"""
        args_str = ', '.join([f"'{arg}'" if isinstance(arg, str) else str(arg) for arg in args])
        sql_query = f"SELECT {function_name}({args_str}) as result"
        return self.execute_sql(sql_query)

# Initialize Databricks client
databricks_client = DatabricksClient(DATABRICKS_HOST, DATABRICKS_TOKEN)

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/tables')
def api_tables():
    """API endpoint to get list of tables"""
    try:
        result = databricks_client.list_tables()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/execute-sql', methods=['POST'])
def api_execute_sql():
    """API endpoint to execute SQL queries"""
    try:
        data = request.get_json()
        sql_query = data.get('query', '')
        
        if not sql_query:
            return jsonify({"error": "No SQL query provided"}), 400
        
        result = databricks_client.execute_sql(sql_query)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/function/<function_name>', methods=['POST'])
def api_function(function_name):
    """API endpoint to execute Databricks functions"""
    try:
        data = request.get_json()
        args = data.get('args', [])
        
        result = databricks_client.run_function(function_name, *args)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/sql-playground')
def sql_playground():
    """SQL playground page"""
    return render_template('sql_playground.html')

@app.route('/functions')
def functions():
    """Functions explorer page"""
    return render_template('functions.html')

@app.route('/data-explorer')
def data_explorer():
    """Data explorer page"""
    return render_template('data_explorer.html')

@app.route('/analytics')
def analytics():
    """Analytics dashboard page"""
    return render_template('analytics.html')

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)