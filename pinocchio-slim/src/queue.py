from fastapi import APIRouter
from datetime import datetime
from typing import List, Dict

# In-memory store for job progress
router = APIRouter()

@router.get("/api/queue/status")
def queue_status():
    """
    Get current queue status: jobs in progress, waiting, and their timing.
    """
    now = datetime.utcnow().timestamp()
    jobs = []
    for job_id, info in progress_store.items():
        jobs.append({
            "job_id": job_id,
            "status": info.get("status"),
            "file_name": info.get("file_name"),
            "start_time": info.get("start_time"),
            "time_in_queue_seconds": now - info.get("start_time", now),
            "eta": info.get("eta"),
            "error": info.get("error"),
        })
    return {
        "queue_length": len(jobs),
        "jobs": jobs
    }