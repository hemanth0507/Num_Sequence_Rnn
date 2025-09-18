// Main JavaScript for Databricks Web Application

$(document).ready(function() {
    // Initialize the application
    initializeApp();
});

function initializeApp() {
    // Add fade-in animation to main content
    $('main').addClass('fade-in');
    
    // Initialize tooltips
    $('[data-bs-toggle="tooltip"]').tooltip();
    
    // Initialize popovers
    $('[data-bs-toggle="popover"]').popover();
    
    // Auto-dismiss alerts after 5 seconds
    setTimeout(function() {
        $('.alert').fadeOut();
    }, 5000);
    
    // Add loading states to buttons
    addButtonLoadingStates();
    
    // Initialize search functionality
    initializeSearch();
    
    // Add smooth scrolling
    addSmoothScrolling();
    
    // Initialize data refresh intervals
    initializeDataRefresh();
}

function addButtonLoadingStates() {
    // Add loading state to buttons with data-loading attribute
    $('[data-loading]').click(function() {
        const $btn = $(this);
        const originalText = $btn.html();
        const loadingText = $btn.data('loading') || 'Loading...';
        
        $btn.html(`<span class="spinner-border spinner-border-sm me-2" role="status"></span>${loadingText}`);
        $btn.prop('disabled', true);
        
        // Restore button after 3 seconds (adjust as needed)
        setTimeout(function() {
            $btn.html(originalText);
            $btn.prop('disabled', false);
        }, 3000);
    });
}

function initializeSearch() {
    // Global search functionality
    $('#global-search').on('input', function() {
        const searchTerm = $(this).val().toLowerCase();
        
        if (searchTerm.length >= 2) {
            performGlobalSearch(searchTerm);
        } else {
            hideSearchResults();
        }
    });
}

function performGlobalSearch(term) {
    // Simulate search results
    const mockResults = [
        { type: 'table', name: 'customers', description: 'Customer information table' },
        { type: 'function', name: 'upper', description: 'Converts string to uppercase' },
        { type: 'query', name: 'SELECT * FROM orders', description: 'Recent query from history' }
    ];
    
    const filteredResults = mockResults.filter(item => 
        item.name.toLowerCase().includes(term) || 
        item.description.toLowerCase().includes(term)
    );
    
    displaySearchResults(filteredResults);
}

function displaySearchResults(results) {
    // Create search results dropdown (implementation would depend on UI framework)
    console.log('Search results:', results);
}

function hideSearchResults() {
    // Hide search results dropdown
    console.log('Hiding search results');
}

function addSmoothScrolling() {
    // Smooth scrolling for anchor links
    $('a[href^="#"]').on('click', function(event) {
        const target = $(this.getAttribute('href'));
        
        if (target.length) {
            event.preventDefault();
            $('html, body').animate({
                scrollTop: target.offset().top - 70
            }, 500);
        }
    });
}

function initializeDataRefresh() {
    // Auto-refresh data every 30 seconds for dashboard
    if (window.location.pathname === '/') {
        setInterval(function() {
            refreshDashboardData();
        }, 30000);
    }
}

function refreshDashboardData() {
    // Refresh dashboard statistics
    console.log('Refreshing dashboard data...');
    
    // Example: Update query count
    const currentCount = parseInt($('#query-count').text()) || 0;
    $('#query-count').text(currentCount);
}

// Utility Functions

function showNotification(message, type = 'info') {
    const alertClass = `alert-${type}`;
    const iconClass = type === 'success' ? 'fa-check-circle' : 
                     type === 'error' ? 'fa-exclamation-triangle' : 
                     type === 'warning' ? 'fa-exclamation-circle' : 'fa-info-circle';
    
    const notification = $(`
        <div class="alert ${alertClass} alert-dismissible fade show notification" role="alert">
            <i class="fas ${iconClass} me-2"></i>
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        </div>
    `);
    
    // Add notification to top of main content
    $('main').prepend(notification);
    
    // Auto-dismiss after 5 seconds
    setTimeout(function() {
        notification.fadeOut(function() {
            $(this).remove();
        });
    }, 5000);
}

function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
    
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

function formatNumber(num) {
    if (num >= 1000000) {
        return (num / 1000000).toFixed(1) + 'M';
    } else if (num >= 1000) {
        return (num / 1000).toFixed(1) + 'K';
    }
    return num.toString();
}

function copyToClipboard(text) {
    navigator.clipboard.writeText(text).then(function() {
        showNotification('Copied to clipboard!', 'success');
    }).catch(function() {
        // Fallback for older browsers
        const textArea = document.createElement('textarea');
        textArea.value = text;
        document.body.appendChild(textArea);
        textArea.select();
        document.execCommand('copy');
        document.body.removeChild(textArea);
        showNotification('Copied to clipboard!', 'success');
    });
}

function downloadData(data, filename, type = 'application/json') {
    const blob = new Blob([data], { type: type });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    document.body.removeChild(a);
}

function validateSQL(sql) {
    // Basic SQL validation
    const keywords = ['SELECT', 'FROM', 'WHERE', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER'];
    const sqlUpper = sql.toUpperCase();
    
    // Check if SQL contains at least one keyword
    const hasKeyword = keywords.some(keyword => sqlUpper.includes(keyword));
    
    if (!hasKeyword) {
        return { valid: false, error: 'SQL query must contain at least one valid keyword' };
    }
    
    // Check for basic syntax issues
    const openParens = (sql.match(/\(/g) || []).length;
    const closeParens = (sql.match(/\)/g) || []).length;
    
    if (openParens !== closeParens) {
        return { valid: false, error: 'Mismatched parentheses in SQL query' };
    }
    
    return { valid: true };
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

function throttle(func, limit) {
    let inThrottle;
    return function() {
        const args = arguments;
        const context = this;
        if (!inThrottle) {
            func.apply(context, args);
            inThrottle = true;
            setTimeout(() => inThrottle = false, limit);
        }
    };
}

// Error Handling
window.addEventListener('error', function(e) {
    console.error('Global error:', e.error);
    showNotification('An unexpected error occurred. Please try again.', 'error');
});

// Handle AJAX errors globally
$(document).ajaxError(function(event, xhr, settings, error) {
    console.error('AJAX error:', error, xhr.responseText);
    
    let message = 'An error occurred while communicating with the server.';
    
    if (xhr.status === 404) {
        message = 'The requested resource was not found.';
    } else if (xhr.status === 500) {
        message = 'A server error occurred. Please try again later.';
    } else if (xhr.status === 0) {
        message = 'Unable to connect to the server. Please check your internet connection.';
    }
    
    showNotification(message, 'error');
});

// Export functions for global use
window.DatabricksApp = {
    showNotification,
    formatBytes,
    formatNumber,
    copyToClipboard,
    downloadData,
    validateSQL,
    escapeHtml,
    debounce,
    throttle
};