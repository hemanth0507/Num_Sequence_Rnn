#!/usr/bin/env python3
"""
Entry point for the Databricks Web Application
This file provides a convenient way to run the application with proper configuration
"""

import os
import sys
from app import app
from config import config, Config

def create_app():
    """Create and configure the Flask application"""
    
    # Get configuration from environment
    config_name = os.environ.get('FLASK_ENV', 'development')
    app_config = config.get(config_name, config['default'])
    
    # Apply configuration
    app.config.from_object(app_config)
    
    # Validate configuration
    is_valid = Config.validate_config()
    
    if not is_valid:
        print("\n" + "="*60)
        print("🚨 CONFIGURATION WARNING")
        print("="*60)
        print("Some required environment variables are missing.")
        print("The application will run in DEMO MODE with limited functionality.")
        print("\nTo enable full functionality, please:")
        print("1. Copy .env.example to .env")
        print("2. Fill in your Databricks credentials")
        print("3. Restart the application")
        print("="*60 + "\n")
    
    return app

def main():
    """Main entry point"""
    
    print("🚀 Starting Databricks Web Application...")
    print(f"📁 Working directory: {os.getcwd()}")
    print(f"🐍 Python version: {sys.version}")
    
    # Create the application
    application = create_app()
    
    # Get host and port from environment or use defaults
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    print(f"🌐 Starting server on http://{host}:{port}")
    print(f"🔧 Debug mode: {'ON' if debug else 'OFF'}")
    
    if debug:
        print("\n💡 Development Tips:")
        print("   - Auto-reload is enabled")
        print("   - Detailed error pages are shown")
        print("   - Use Ctrl+C to stop the server")
    
    print("\n" + "="*60)
    print("🎉 Application is ready!")
    print("="*60)
    
    try:
        # Run the application
        application.run(
            host=host,
            port=port,
            debug=debug,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down gracefully...")
    except Exception as e:
        print(f"\n❌ Error starting application: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()