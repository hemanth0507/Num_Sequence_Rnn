#!/usr/bin/env python3
"""
Databricks Web Application Demo Script
This script demonstrates the key features of the web application
"""

import requests
import json
import time

# Base URL for the application
BASE_URL = "http://localhost:5000"

def test_endpoint(endpoint, method='GET', data=None):
    """Test an API endpoint"""
    try:
        url = f"{BASE_URL}{endpoint}"
        if method == 'GET':
            response = requests.get(url, timeout=5)
        elif method == 'POST':
            response = requests.post(url, json=data, timeout=5)
        
        return {
            'status_code': response.status_code,
            'success': response.status_code == 200,
            'content_type': response.headers.get('content-type', ''),
            'response_size': len(response.content)
        }
    except Exception as e:
        return {
            'status_code': 0,
            'success': False,
            'error': str(e),
            'response_size': 0
        }

def main():
    """Run demo tests"""
    print("🚀 Databricks Web Application Demo")
    print("=" * 50)
    
    # Test endpoints
    endpoints = [
        ('/', 'Dashboard'),
        ('/sql-playground', 'SQL Playground'),
        ('/functions', 'Functions Explorer'),
        ('/data-explorer', 'Data Explorer'),
        ('/analytics', 'Analytics Dashboard'),
        ('/api/tables', 'Tables API'),
    ]
    
    print("\n📊 Testing Web Pages:")
    print("-" * 30)
    
    for endpoint, name in endpoints:
        result = test_endpoint(endpoint)
        status = "✅" if result['success'] else "❌"
        print(f"{status} {name:<20} | Status: {result['status_code']} | Size: {result['response_size']} bytes")
        time.sleep(0.5)
    
    # Test API endpoints
    print("\n🔌 Testing API Endpoints:")
    print("-" * 30)
    
    # Test SQL execution
    sql_result = test_endpoint('/api/execute-sql', 'POST', {
        'query': 'SELECT current_timestamp() as test_time'
    })
    status = "✅" if sql_result['success'] else "❌"
    print(f"{status} SQL Execution API    | Status: {sql_result['status_code']}")
    
    # Test function execution
    func_result = test_endpoint('/api/function/upper', 'POST', {
        'args': ['hello world']
    })
    status = "✅" if func_result['success'] else "❌"
    print(f"{status} Function Execution  | Status: {func_result['status_code']}")
    
    print("\n🎉 Demo Features Available:")
    print("-" * 30)
    print("• Interactive SQL Editor with syntax highlighting")
    print("• Function Explorer with 25+ built-in Databricks functions")
    print("• Data catalog browser with table schema viewer")
    print("• Analytics dashboard with interactive charts")
    print("• Modern responsive UI built with Bootstrap 5")
    print("• Real-time data updates and visualizations")
    
    print(f"\n🌐 Access the application at: {BASE_URL}")
    print("\n💡 Features:")
    print("   - SQL Playground: Execute queries and view results")
    print("   - Functions Explorer: Test Databricks functions")
    print("   - Data Explorer: Browse your data catalog")
    print("   - Analytics Dashboard: Interactive data visualizations")
    
    print("\n⚙️  Configuration:")
    print("   - Edit .env file to connect to your Databricks workspace")
    print("   - Currently running in demo mode")
    
    print("\n" + "=" * 50)

if __name__ == '__main__':
    main()