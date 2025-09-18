# Databricks Web Application

A modern, responsive web application that integrates with Databricks functions and provides a comprehensive interface for data analytics, SQL querying, and data exploration.

## 🚀 Features

- **SQL Playground**: Interactive SQL editor with syntax highlighting, query history, and result visualization
- **Function Explorer**: Browse and test Databricks built-in functions with examples and documentation
- **Data Explorer**: Navigate your data catalog, examine table schemas, and preview data
- **Analytics Dashboard**: Interactive charts and KPIs with real-time data visualization
- **Modern UI**: Responsive design built with Bootstrap 5 and custom styling
- **Real-time Updates**: Live data refresh and interactive components

## 📋 Prerequisites

- Python 3.8 or higher
- Databricks workspace with API access
- Databricks personal access token

## 🛠️ Installation

1. **Clone the repository** (or use the existing files):
   ```bash
   git clone <repository-url>
   cd databricks-web-app
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` file with your Databricks credentials:
   ```env
   DATABRICKS_HOST=https://your-databricks-instance.cloud.databricks.com
   DATABRICKS_TOKEN=your-databricks-access-token
   DATABRICKS_CLUSTER_ID=your-cluster-id
   SECRET_KEY=your-secret-key-here
   ```

4. **Run the application**:
   ```bash
   python app.py
   ```

5. **Access the application**:
   Open your browser and navigate to `http://localhost:5000`

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `DATABRICKS_HOST` | Your Databricks workspace URL | Yes |
| `DATABRICKS_TOKEN` | Personal access token | Yes |
| `DATABRICKS_CLUSTER_ID` | Cluster/Warehouse ID for SQL execution | Yes |
| `SECRET_KEY` | Flask secret key for sessions | No (auto-generated) |
| `FLASK_ENV` | Environment (development/production) | No |
| `FLASK_DEBUG` | Enable debug mode | No |

### Getting Databricks Credentials

1. **Databricks Host**: Your workspace URL (e.g., `https://dbc-12345678-9abc.cloud.databricks.com`)
2. **Access Token**: 
   - Go to User Settings > Access Tokens
   - Click "Generate New Token"
   - Copy the generated token
3. **Cluster ID**: 
   - Go to SQL Warehouses or Compute
   - Copy the ID of your cluster/warehouse

## 📁 Project Structure

```
databricks-web-app/
├── app.py                 # Main Flask application
├── config.py             # Configuration settings
├── requirements.txt      # Python dependencies
├── .env.example         # Environment variables template
├── templates/           # HTML templates
│   ├── base.html        # Base template
│   ├── index.html       # Dashboard
│   ├── sql_playground.html
│   ├── functions.html
│   ├── data_explorer.html
│   ├── analytics.html
│   ├── 404.html
│   └── 500.html
├── static/              # Static assets
│   ├── css/
│   │   └── style.css    # Custom styles
│   ├── js/
│   │   └── app.js       # JavaScript functionality
│   └── img/             # Images
└── README.md           # This file
```

## 🎯 Usage

### SQL Playground
- Write and execute SQL queries against your Databricks cluster
- View results in table, JSON, or chart format
- Access query history and sample queries
- Syntax highlighting and auto-completion

### Function Explorer
- Browse Databricks functions by category
- Test functions with custom parameters
- View function documentation and examples
- Search and filter functions

### Data Explorer
- Navigate your data catalog structure
- Examine table schemas and metadata
- Preview table data with filtering
- Generate sample data for testing

### Analytics Dashboard
- View key performance indicators (KPIs)
- Interactive charts and visualizations
- Real-time data updates
- Export capabilities

## 🔌 API Endpoints

- `GET /` - Dashboard
- `GET /sql-playground` - SQL editor interface
- `GET /functions` - Functions explorer
- `GET /data-explorer` - Data browser
- `GET /analytics` - Analytics dashboard
- `POST /api/execute-sql` - Execute SQL queries
- `POST /api/function/<name>` - Execute specific function
- `GET /api/tables` - List available tables

## 🚀 Deployment

### Local Development
```bash
export FLASK_ENV=development
export FLASK_DEBUG=True
python app.py
```

### Production Deployment

1. **Using Gunicorn**:
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 app:app
   ```

2. **Using Docker** (create Dockerfile):
   ```dockerfile
   FROM python:3.9-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   COPY . .
   EXPOSE 5000
   CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
   ```

3. **Environment Variables for Production**:
   ```env
   FLASK_ENV=production
   FLASK_DEBUG=False
   SECRET_KEY=your-production-secret-key
   ```

## 🛡️ Security Considerations

- Store sensitive credentials in environment variables
- Use HTTPS in production
- Implement proper authentication and authorization
- Validate and sanitize user inputs
- Use secure session cookies
- Implement rate limiting for API endpoints

## 🔧 Customization

### Adding New Features
1. Create new route in `app.py`
2. Add corresponding HTML template
3. Update navigation in `base.html`
4. Add any required JavaScript/CSS

### Styling
- Modify `static/css/style.css` for custom styles
- Update color scheme in CSS variables
- Add new components following Bootstrap conventions

### Database Integration
- Uncomment database-related code in `app.py`
- Install database drivers (e.g., `psycopg2` for PostgreSQL)
- Update `DATABASE_URL` in environment variables

## 📊 Monitoring and Logging

The application includes:
- Error handling and logging
- Performance monitoring hooks
- User activity tracking
- API usage statistics

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Troubleshooting

### Common Issues

1. **Connection Error**: Verify Databricks credentials and network connectivity
2. **Authentication Failed**: Check access token validity and permissions
3. **Cluster Not Found**: Ensure cluster/warehouse ID is correct and running
4. **Permission Denied**: Verify user has necessary permissions in Databricks

### Debug Mode
Enable debug mode for detailed error messages:
```bash
export FLASK_DEBUG=True
python app.py
```

### Logs
Check application logs for detailed error information:
```bash
tail -f app.log
```

## 📞 Support

For support and questions:
- Check the troubleshooting section
- Review Databricks documentation
- Open an issue in the repository

---

**Note**: This application provides a web interface to Databricks functionality. Ensure you have proper permissions and follow your organization's data governance policies.