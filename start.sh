#!/bin/bash

# Databricks Web Application Startup Script
# This script sets up the environment and starts the application

set -e  # Exit on any error

echo "🚀 Databricks Web Application Startup Script"
echo "============================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
print_status "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
print_success "Python $PYTHON_VERSION found"

# Check if pip is installed
print_status "Checking pip installation..."
if ! command -v pip3 &> /dev/null; then
    print_error "pip3 is not installed. Please install pip."
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    python3 -m venv venv
    print_success "Virtual environment created"
else
    print_status "Virtual environment already exists"
fi

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate
print_success "Virtual environment activated"

# Upgrade pip
print_status "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1

# Install dependencies
print_status "Installing dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    print_success "Dependencies installed"
else
    print_error "requirements.txt not found"
    exit 1
fi

# Check for environment file
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        print_warning "No .env file found. Creating from .env.example..."
        cp .env.example .env
        print_warning "Please edit .env file with your Databricks credentials before running the application."
        print_warning "Required variables: DATABRICKS_HOST, DATABRICKS_TOKEN, DATABRICKS_CLUSTER_ID"
    else
        print_error "No .env.example file found. Please create environment configuration."
        exit 1
    fi
else
    print_success "Environment file found"
fi

# Set default environment variables
export FLASK_APP=app.py
export FLASK_ENV=${FLASK_ENV:-development}

# Check if running in development or production
if [ "$FLASK_ENV" = "production" ]; then
    print_status "Starting in PRODUCTION mode..."
    
    # Check if gunicorn is installed
    if ! pip show gunicorn > /dev/null 2>&1; then
        print_status "Installing gunicorn for production..."
        pip install gunicorn
    fi
    
    # Start with gunicorn
    print_success "Starting application with gunicorn..."
    exec gunicorn -w 4 -b 0.0.0.0:5000 --access-logfile - --error-logfile - app:app
else
    print_status "Starting in DEVELOPMENT mode..."
    print_status "Debug mode is enabled"
    
    # Start the application
    print_success "Starting Flask development server..."
    exec python3 run.py
fi