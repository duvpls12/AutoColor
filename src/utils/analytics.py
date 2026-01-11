"""
Analytics and Reporting

Provides analytics on processing jobs and performance metrics.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Any
from datetime import datetime, timedelta
from enum import Enum
import json
import statistics


class JobStatus(Enum):
    """Job processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ProcessingMetrics:
    """Metrics for a single processing operation."""
    file_path: str
    start_time: datetime
    end_time: Optional[datetime] = None
    status: JobStatus = JobStatus.PENDING

    # Timing breakdown
    decode_time: float = 0.0
    analyze_time: float = 0.0
    correction_time: float = 0.0
    encode_time: float = 0.0
    total_time: float = 0.0

    # File metrics
    input_size: int = 0
    output_size: int = 0
    frame_count: int = 0
    frames_per_second: float = 0.0

    # Quality metrics
    detected_log_format: str = ""
    corrections_applied: List[str] = field(default_factory=list)
    error_message: str = ""

    def complete(self) -> None:
        """Mark job as completed and calculate totals."""
        self.end_time = datetime.now()
        self.status = JobStatus.COMPLETED
        self.total_time = (self.end_time - self.start_time).total_seconds()

        if self.frame_count > 0 and self.total_time > 0:
            self.frames_per_second = self.frame_count / self.total_time

    def fail(self, error: str) -> None:
        """Mark job as failed."""
        self.end_time = datetime.now()
        self.status = JobStatus.FAILED
        self.error_message = error
        self.total_time = (self.end_time - self.start_time).total_seconds()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "file_path": self.file_path,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "status": self.status.value,
            "decode_time": self.decode_time,
            "analyze_time": self.analyze_time,
            "correction_time": self.correction_time,
            "encode_time": self.encode_time,
            "total_time": self.total_time,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "frame_count": self.frame_count,
            "frames_per_second": self.frames_per_second,
            "detected_log_format": self.detected_log_format,
            "corrections_applied": self.corrections_applied,
            "error_message": self.error_message
        }


@dataclass
class SessionStats:
    """Statistics for a processing session."""
    session_id: str
    start_time: datetime
    end_time: Optional[datetime] = None

    total_files: int = 0
    completed_files: int = 0
    failed_files: int = 0

    total_frames: int = 0
    total_input_size: int = 0
    total_output_size: int = 0

    total_processing_time: float = 0.0
    average_fps: float = 0.0
    average_file_time: float = 0.0

    metrics: List[ProcessingMetrics] = field(default_factory=list)

    def add_metrics(self, metrics: ProcessingMetrics) -> None:
        """Add metrics from a processed file."""
        self.metrics.append(metrics)
        self.total_files += 1

        if metrics.status == JobStatus.COMPLETED:
            self.completed_files += 1
            self.total_frames += metrics.frame_count
            self.total_input_size += metrics.input_size
            self.total_output_size += metrics.output_size
            self.total_processing_time += metrics.total_time
        elif metrics.status == JobStatus.FAILED:
            self.failed_files += 1

        # Update averages
        if self.completed_files > 0:
            self.average_file_time = self.total_processing_time / self.completed_files
            if self.total_processing_time > 0:
                self.average_fps = self.total_frames / self.total_processing_time

    def finalize(self) -> None:
        """Finalize session statistics."""
        self.end_time = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "total_files": self.total_files,
            "completed_files": self.completed_files,
            "failed_files": self.failed_files,
            "total_frames": self.total_frames,
            "total_input_size": self.total_input_size,
            "total_output_size": self.total_output_size,
            "total_processing_time": self.total_processing_time,
            "average_fps": self.average_fps,
            "average_file_time": self.average_file_time,
            "metrics": [m.to_dict() for m in self.metrics]
        }


class AnalyticsManager:
    """
    Manages analytics collection and reporting.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize analytics manager.

        Args:
            data_dir: Directory to store analytics data
        """
        self.data_dir = Path(data_dir) if data_dir else Path.home() / ".realgrade" / "analytics"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.current_session: Optional[SessionStats] = None
        self.sessions: List[SessionStats] = []

    def start_session(self) -> SessionStats:
        """Start a new processing session."""
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_session = SessionStats(
            session_id=session_id,
            start_time=datetime.now()
        )
        return self.current_session

    def end_session(self) -> Optional[SessionStats]:
        """End the current session and save stats."""
        if self.current_session:
            self.current_session.finalize()
            self.sessions.append(self.current_session)
            self._save_session(self.current_session)

            session = self.current_session
            self.current_session = None
            return session
        return None

    def start_file_processing(self, file_path: Path) -> ProcessingMetrics:
        """Start tracking a file processing operation."""
        metrics = ProcessingMetrics(
            file_path=str(file_path),
            start_time=datetime.now(),
            status=JobStatus.PROCESSING
        )

        if file_path.exists():
            metrics.input_size = file_path.stat().st_size

        return metrics

    def complete_file_processing(
        self,
        metrics: ProcessingMetrics,
        output_path: Optional[Path] = None
    ) -> None:
        """Complete tracking a file processing operation."""
        metrics.complete()

        if output_path and output_path.exists():
            metrics.output_size = output_path.stat().st_size

        if self.current_session:
            self.current_session.add_metrics(metrics)

    def fail_file_processing(
        self,
        metrics: ProcessingMetrics,
        error: str
    ) -> None:
        """Mark file processing as failed."""
        metrics.fail(error)

        if self.current_session:
            self.current_session.add_metrics(metrics)

    def _save_session(self, session: SessionStats) -> None:
        """Save session data to file."""
        filename = f"session_{session.session_id}.json"
        filepath = self.data_dir / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(session.to_dict(), f, indent=2)

    def load_sessions(self, limit: int = 100) -> List[SessionStats]:
        """Load recent session data."""
        sessions = []

        session_files = sorted(
            self.data_dir.glob("session_*.json"),
            reverse=True
        )[:limit]

        for filepath in session_files:
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                session = SessionStats(
                    session_id=data["session_id"],
                    start_time=datetime.fromisoformat(data["start_time"]),
                    end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
                    total_files=data.get("total_files", 0),
                    completed_files=data.get("completed_files", 0),
                    failed_files=data.get("failed_files", 0),
                    total_frames=data.get("total_frames", 0),
                    total_input_size=data.get("total_input_size", 0),
                    total_output_size=data.get("total_output_size", 0),
                    total_processing_time=data.get("total_processing_time", 0.0),
                    average_fps=data.get("average_fps", 0.0),
                    average_file_time=data.get("average_file_time", 0.0)
                )
                sessions.append(session)

            except Exception as e:
                print(f"Warning: Could not load session {filepath}: {e}")

        return sessions

    def get_aggregate_stats(self, days: int = 30) -> Dict[str, Any]:
        """
        Get aggregate statistics over a time period.

        Args:
            days: Number of days to include

        Returns:
            Aggregate statistics dictionary
        """
        cutoff = datetime.now() - timedelta(days=days)
        sessions = self.load_sessions()

        # Filter by date
        sessions = [s for s in sessions if s.start_time >= cutoff]

        if not sessions:
            return {
                "period_days": days,
                "total_sessions": 0,
                "total_files": 0,
                "total_frames": 0,
                "total_time_hours": 0,
                "average_fps": 0,
                "success_rate": 0
            }

        total_files = sum(s.total_files for s in sessions)
        completed_files = sum(s.completed_files for s in sessions)
        total_frames = sum(s.total_frames for s in sessions)
        total_time = sum(s.total_processing_time for s in sessions)

        fps_values = [s.average_fps for s in sessions if s.average_fps > 0]

        return {
            "period_days": days,
            "total_sessions": len(sessions),
            "total_files": total_files,
            "completed_files": completed_files,
            "failed_files": sum(s.failed_files for s in sessions),
            "total_frames": total_frames,
            "total_time_hours": total_time / 3600,
            "average_fps": statistics.mean(fps_values) if fps_values else 0,
            "success_rate": (completed_files / total_files * 100) if total_files > 0 else 0,
            "total_input_gb": sum(s.total_input_size for s in sessions) / (1024**3),
            "total_output_gb": sum(s.total_output_size for s in sessions) / (1024**3)
        }

    def generate_report(self, session: Optional[SessionStats] = None) -> str:
        """
        Generate a text report for a session.

        Args:
            session: Session to report on (default: current/last session)

        Returns:
            Formatted report string
        """
        if session is None:
            session = self.current_session or (self.sessions[-1] if self.sessions else None)

        if session is None:
            return "No session data available."

        lines = [
            "=" * 60,
            "RealGrade Pro - Processing Report",
            "=" * 60,
            "",
            f"Session ID: {session.session_id}",
            f"Start Time: {session.start_time.strftime('%Y-%m-%d %H:%M:%S')}",
        ]

        if session.end_time:
            lines.append(f"End Time:   {session.end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            duration = session.end_time - session.start_time
            lines.append(f"Duration:   {duration}")

        lines.extend([
            "",
            "-" * 40,
            "File Statistics",
            "-" * 40,
            f"Total Files:     {session.total_files}",
            f"Completed:       {session.completed_files}",
            f"Failed:          {session.failed_files}",
            f"Success Rate:    {(session.completed_files / session.total_files * 100):.1f}%" if session.total_files > 0 else "N/A",
            "",
            "-" * 40,
            "Performance Metrics",
            "-" * 40,
            f"Total Frames:    {session.total_frames:,}",
            f"Processing Time: {session.total_processing_time:.1f} seconds",
            f"Average FPS:     {session.average_fps:.1f}",
            f"Avg File Time:   {session.average_file_time:.1f} seconds",
            "",
            "-" * 40,
            "Data Processed",
            "-" * 40,
            f"Input Size:      {session.total_input_size / (1024**3):.2f} GB",
            f"Output Size:     {session.total_output_size / (1024**3):.2f} GB",
        ])

        if session.failed_files > 0:
            lines.extend([
                "",
                "-" * 40,
                "Failed Files",
                "-" * 40,
            ])
            for m in session.metrics:
                if m.status == JobStatus.FAILED:
                    lines.append(f"  {Path(m.file_path).name}: {m.error_message}")

        lines.extend([
            "",
            "=" * 60
        ])

        return "\n".join(lines)
