import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any

from croniter import croniter
from hermes_time import now as _hermes_now
from cron.jobs import load_jobs, _normalize_job_record

def get_job_projections(days: int = 7, days_past: int = 0) -> List[Dict[str, Any]]:
    """
    Calculate occurrences of all enabled cron jobs within the given window.
    """
    jobs = load_jobs()
    now = _hermes_now()
    start_date = now - timedelta(days=days_past)
    end_date = now + timedelta(days=days)
    
    projections = []
    
    for job in jobs:
        if not job.get("enabled", True):
            continue
            
        job = _normalize_job_record(job)
        schedule = job.get("schedule", {})
        kind = schedule.get("kind")
        
        # Determine occurrences based on schedule type
        occurrences = []
        
        if kind == "cron":
            expr = schedule.get("expr")
            if expr:
                try:
                    # Start calculation from start_date
                    iter = croniter(expr, start_date)
                    while True:
                        nxt = iter.get_next(datetime)
                        if nxt > end_date:
                            break
                        occurrences.append(nxt.isoformat())
                except Exception:
                    pass
        
        elif kind == "interval":
            minutes = schedule.get("minutes")
            if minutes:
                # For interval jobs, we'll project from base_time backwards and forwards
                base_time = now
                next_run_str = job.get("next_run_at")
                if next_run_str:
                    try:
                        base_time = datetime.fromisoformat(next_run_str)
                    except ValueError:
                        pass
                
                # Calculate backwards to start_date
                current = base_time
                while current >= start_date:
                    if current <= end_date:
                        occurrences.append(current.isoformat())
                    current -= timedelta(minutes=minutes)
                
                # Calculate forwards to end_date
                current = base_time + timedelta(minutes=minutes)
                while current <= end_date:
                    occurrences.append(current.isoformat())
                    current += timedelta(minutes=minutes)
                occurrences.sort()
                    
        elif kind == "once":
            run_at_str = schedule.get("run_at")
            if run_at_str:
                try:
                    run_at = datetime.fromisoformat(run_at_str)
                    if start_date <= run_at <= end_date:
                        occurrences.append(run_at.isoformat())
                except ValueError:
                    pass
        
        if occurrences:
            projections.append({
                "id": job["id"],
                "name": job["name"],
                "schedule_display": job["schedule_display"],
                "occurrences": occurrences
            })
            
    return projections

def get_job_window(days_past: int = 2, days_future: int = 5) -> List[Dict[str, Any]]:
    """
    Calculate job occurrences for a sliding window: past N days and future M days.
    """
    return get_job_projections(days=days_future, days_past=days_past)
