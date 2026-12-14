# Smartphone Recommendation System - Setup Guide

## Project Structure

```
smartphone-recommendation/
│
├── backend/
│   ├── app.py                 # Flask backend server
│   ├── requirements.txt       # Python dependencies
│   └── smartphones.csv        # Dataset
│
├── frontend/
│   └── smartphone.html        # HTML frontend interface
│
└── README.md                  # This file
```

## Installation Steps

### 1. Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- A modern web browser (Chrome, Firefox, Edge, or Safari)

### 2. Backend Setup

#### Step 1: Create Project Directory
```bash
mkdir smartphone-recommendation
cd smartphone-recommendation
mkdir backend frontend
```

#### Step 2: Install Python Dependencies
```bash
cd backend

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

#### Step 3: Add Dataset
Place your `smartphones.csv` file in the `backend` directory.

#### Step 4: Start the Backend Server
```bash
python app.py
```

You should see:
```
Starting Smartphone Recommendation System Backend...
Loaded XXXX smartphones from dataset
Server running on http://localhost:5000
```

### 3. Frontend Setup

#### Step 1: Save HTML File
Save `smartphone.html` in the `frontend` directory.

#### Step 2: Open in Browser
Simply double-click `smartphone.html` or open it in your browser.

The frontend will automatically connect to the backend at `http://localhost:5000`.

## How It Works

### KNN Algorithm Implementation

The system uses **K-Nearest Neighbors (KNN)** with **Euclidean Distance** to find similar smartphones:

1. **Feature Extraction**: Extracts key features from each smartphone:
   - Price (25% weight)
   - RAM (15% weight)
   - Storage (15% weight)
   - Performance Score (20% weight)
   - Camera Quality (15% weight)
   - Battery Capacity (10% weight)

2. **Normalization**: All features are normalized to 0-1 range for fair comparison.

3. **Distance Calculation**: Uses weighted Euclidean distance:
   ```
   distance = √(Σ(weight_i × (user_feature_i - phone_feature_i))²)
   ```

4. **Similarity Score**: Converts distance to percentage:
   ```
   similarity = (1 - distance/max_distance) × 100
   ```

5. **Ranking**: Returns top 6 most similar smartphones.

## API Endpoints

### 1. POST `/api/recommend`
Main recommendation endpoint.

**Request Body:**
```json
{
  "budget": 800,
  "ram": 8,
  "storage": 256,
  "cameraImportance": 3,
  "batteryImportance": 4,
  "screenSize": "standard",
  "brand": "apple",
  "performance": "high",
  "features": ["5g", "fast-charging"]
}
```

**Response:**
```json
{
  "success": true,
  "recommendations": [
    {
      "name": "Apple iPhone 15",
      "brand": "Apple",
      "price": 799,
      "ram": 6,
      "storage": 128,
      "similarity": 95,
      ...
    }
  ],
  "total_found": 234
}
```

### 2. GET `/api/health`
Check server status.

### 3. GET `/api/brands`
Get list of available brands.

### 4. GET `/api/stats`
Get dataset statistics.

## Testing the System

### Test Backend Independently

```bash
# Test health endpoint
curl http://localhost:5000/api/health

# Test recommendation (Windows PowerShell)
$body = @{
    budget = 800
    ram = 8
    storage = 256
    cameraImportance = 3
    batteryImportance = 4
    screenSize = "standard"
    performance = "moderate"
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:5000/api/recommend -Method Post -Body $body -ContentType "application/json"

# Test recommendation (Linux/Mac)
curl -X POST http://localhost:5000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "budget": 800,
    "ram": 8,
    "storage": 256,
    "cameraImportance": 3,
    "batteryImportance": 4,
    "screenSize": "standard",
    "performance": "moderate"
  }'
```

## Troubleshooting

### Issue: Backend won't start
- **Solution**: Check if port 5000 is already in use
  ```bash
  # Change port in app.py:
  app.run(debug=True, port=5001)
  
  # Update frontend fetch URL to:
  fetch('http://localhost:5001/api/recommend', ...)
  ```

### Issue: CORS errors in browser
- **Solution**: Make sure Flask-CORS is installed and CORS(app) is in app.py

### Issue: "Failed to connect to server" in frontend
- **Solution**: 
  1. Check if backend is running
  2. Check browser console for errors
  3. Verify the fetch URL in HTML matches your backend address

### Issue: No recommendations returned
- **Solution**: 
  1. Try relaxing budget constraint
  2. Remove brand filter
  3. Change screen size to "any"
  4. Check backend console for errors

## Dataset Information

The system uses a CSV file with the following columns:
- Brand, Model, Mobile Weight
- RAM, ROM (Storage)
- Front Camera, Back Camera
- Processor, Battery Capacity
- Screen Size, Launched Price (USA)
- Launched Year

Total smartphones in dataset: **1000+** from brands including:
- Apple, Samsung, Google, OnePlus
- Xiaomi, Oppo, Vivo, Realme
- Motorola, Huawei, Honor, Nokia
- Sony, Tecno, Infinix, POCO, Lenovo

## Performance Optimization Tips

1. **For large datasets**: Add caching
2. **For faster responses**: Pre-compute normalized features
3. **For better accuracy**: Tune feature weights based on user feedback
4. **For production**: Use gunicorn instead of Flask development server

## Future Enhancements

- [ ] Add user feedback mechanism to improve recommendations
- [ ] Implement collaborative filtering
- [ ] Add smartphone comparison feature
- [ ] Save user preferences
- [ ] Add price tracking and alerts
- [ ] Mobile responsive design improvements

## Credits

**FYP Project**: Smartphone Recommendation System using KNN
**Algorithm**: K-Nearest Neighbors with Euclidean Distance
**Technology Stack**: Flask (Python), HTML/CSS/JavaScript, Pandas, NumPy

---

## Quick Start Commands

```bash
# Terminal 1 - Backend
cd backend
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py

# Terminal 2 - Frontend
cd frontend
# Open smartphone.html in browser
```

**That's it! Your smartphone recommendation system is ready to use! 🎉**