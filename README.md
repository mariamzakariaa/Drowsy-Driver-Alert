
## Running the Web Application Locally

To run the application, start the FastAPI backend and React frontend in two separate terminals.

### 1. Start the FastAPI Backend

Open a terminal from the `portfolio` directory and run:

```powershell
cd drowsy-driver-alert-web\backend
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The backend will run at `http://127.0.0.1:8000`.

### 2. Start the React Frontend

Open a **second terminal** from the `portfolio` directory and run:

```powershell
cd drowsy-driver-alert-web\frontend
npm run dev
```

### 3. Open the Application

Once both servers are running, open your browser and visit:

**http://localhost:5173**

> **Note:** Keep both terminal windows open while using the application.
