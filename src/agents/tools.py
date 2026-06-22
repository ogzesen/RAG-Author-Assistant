"""Agentic tools for email and calendar operations."""

import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional
from icalendar import Calendar, Event
import pytz

import config


class EmailTool:
    """Tool for sending emails with summaries."""
    
    def __init__(
        self,
        smtp_server: str = None,
        smtp_port: int = None,
        username: str = None,
        password: str = None,
        output_dir: Path = None,
        simulate: bool = True
    ):
        """Initialize the email tool.
        
        Args:
            smtp_server: SMTP server address.
            smtp_port: SMTP server port.
            username: SMTP username.
            password: SMTP password.
            output_dir: Directory to save simulated emails.
            simulate: Whether to simulate instead of actually sending.
        """
        self.smtp_server = smtp_server or config.SMTP_SERVER
        self.smtp_port = smtp_port or config.SMTP_PORT
        self.username = username or config.SMTP_USERNAME
        self.password = password or config.SMTP_PASSWORD
        self.output_dir = output_dir or config.OUTPUT_DIR
        self.simulate = simulate
        
        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def send_email(
        self,
        to_address: str,
        subject: str,
        body: str,
        from_address: str = None
    ) -> Dict[str, Any]:
        """Send an email.
        
        Args:
            to_address: Recipient email address.
            subject: Email subject.
            body: Email body content.
            from_address: Sender email address.
            
        Returns:
            Dictionary with operation result.
        """
        from_address = from_address or self.username or "assistant@example.com"
        
        if self.simulate:
            return self._simulate_email(to_address, subject, body, from_address)
        else:
            return self._send_real_email(to_address, subject, body, from_address)
    
    def _simulate_email(
        self,
        to_address: str,
        subject: str,
        body: str,
        from_address: str
    ) -> Dict[str, Any]:
        """Simulate sending an email by saving to a file.
        
        Args:
            to_address: Recipient email address.
            subject: Email subject.
            body: Email body content.
            from_address: Sender email address.
            
        Returns:
            Dictionary with operation result.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"email_{timestamp}.txt"
        filepath = self.output_dir / filename
        
        email_content = f"""=== SİMÜLE EDİLMİŞ E-POSTA ===
Tarih: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Kimden: {from_address}
Kime: {to_address}
Konu: {subject}

{'='*50}

{body}

{'='*50}
[Bu e-posta simüle edilmiştir ve gerçekten gönderilmemiştir]
"""
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(email_content)
        
        return {
            "success": True,
            "simulated": True,
            "message": f"E-posta simüle edildi ve kaydedildi: {filepath}",
            "filepath": str(filepath),
            "to": to_address,
            "subject": subject
        }
    
    def _send_real_email(
        self,
        to_address: str,
        subject: str,
        body: str,
        from_address: str
    ) -> Dict[str, Any]:
        """Actually send an email via SMTP.
        
        Args:
            to_address: Recipient email address.
            subject: Email subject.
            body: Email body content.
            from_address: Sender email address.
            
        Returns:
            Dictionary with operation result.
        """
        if not self.username or not self.password:
            return {
                "success": False,
                "error": "SMTP kimlik bilgileri yapılandırılmamış",
                "message": "E-posta gönderilemedi: Lütfen config.py dosyasında SMTP ayarlarını yapılandırın"
            }
        
        try:
            # Create message
            msg = MIMEMultipart()
            msg["From"] = from_address
            msg["To"] = to_address
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain", "utf-8"))
            
            # Send via SMTP
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.send_message(msg)
            
            return {
                "success": True,
                "simulated": False,
                "message": f"E-posta başarıyla gönderildi: {to_address}",
                "to": to_address,
                "subject": subject
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"E-posta gönderilirken hata oluştu: {e}"
            }
    
    def format_summary_email(
        self,
        summary: str,
        topic: str,
        sources: list = None,
        author_name: str = None
    ) -> Dict[str, str]:
        """Format a summary as an email.
        
        Args:
            summary: Summary content.
            topic: Topic of the summary.
            sources: List of source references.
            author_name: Name of the author.
            
        Returns:
            Dictionary with subject and body.
        """
        author_name = author_name or config.AUTHOR_NAME
        
        subject = f"{author_name} - {topic} Özeti"
        
        sources_text = ""
        if sources:
            sources_text = "\n\nKaynaklar:\n"
            for source in sources:
                sources_text += f"- {source.get('source', 'Bilinmeyen')}\n"
        
        body = f"""Sayın Okuyucu,

{author_name}'ın eserleri hakkında "{topic}" konusundaki özeti sizinle paylaşmak istiyorum.

{'-'*40}

{summary}

{'-'*40}
{sources_text}

Bu özet, {author_name}'ın eserlerinden otomatik olarak oluşturulmuştur.

Saygılarımla,
{author_name} Eserleri Asistanı
"""
        
        return {
            "subject": subject,
            "body": body
        }


class CalendarTool:
    """Tool for creating calendar events."""
    
    def __init__(self, output_dir: Path = None, timezone: str = "Europe/Istanbul"):
        """Initialize the calendar tool.
        
        Args:
            output_dir: Directory to save calendar files.
            timezone: Timezone for events.
        """
        self.output_dir = output_dir or config.OUTPUT_DIR
        self.timezone = pytz.timezone(timezone)
        
        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_event(
        self,
        title: str,
        description: str = "",
        date: str = None,
        time: str = "10:00",
        duration_hours: float = 1.0
    ) -> Dict[str, Any]:
        """Create a calendar event and save as .ics file.
        
        Args:
            title: Event title.
            description: Event description.
            date: Event date (YYYY-MM-DD format), defaults to tomorrow.
            time: Event time (HH:MM format).
            duration_hours: Event duration in hours.
            
        Returns:
            Dictionary with operation result.
        """
        try:
            # Parse date
            if date:
                event_date = datetime.strptime(date, "%Y-%m-%d")
            else:
                event_date = datetime.now() + timedelta(days=1)
            
            # Parse time
            hour, minute = map(int, time.split(":"))
            
            # Create datetime with timezone
            start_dt = self.timezone.localize(
                event_date.replace(hour=hour, minute=minute, second=0, microsecond=0)
            )
            end_dt = start_dt + timedelta(hours=duration_hours)
            
            # Create calendar and event
            cal = Calendar()
            cal.add("prodid", "-//Turkish Author RAG Agent//EN")
            cal.add("version", "2.0")
            
            event = Event()
            event.add("summary", title)
            event.add("description", description)
            event.add("dtstart", start_dt)
            event.add("dtend", end_dt)
            event.add("dtstamp", datetime.now(self.timezone))
            
            cal.add_component(event)
            
            # Save to file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"event_{timestamp}.ics"
            filepath = self.output_dir / filename
            
            with open(filepath, "wb") as f:
                f.write(cal.to_ical())
            
            return {
                "success": True,
                "message": f"Takvim etkinliği oluşturuldu: {filepath}",
                "filepath": str(filepath),
                "event": {
                    "title": title,
                    "description": description,
                    "start": start_dt.isoformat(),
                    "end": end_dt.isoformat(),
                    "duration_hours": duration_hours
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"Takvim etkinliği oluşturulurken hata: {e}"
            }
    
    def parse_event_from_json(self, json_str: str) -> Dict[str, Any]:
        """Parse event details from JSON string.
        
        Args:
            json_str: JSON string with event details.
            
        Returns:
            Dictionary with parsed event details.
        """
        try:
            # Try to extract JSON from the string
            # Handle cases where LLM adds extra text
            json_str = json_str.strip()
            
            # Find JSON object in string
            start_idx = json_str.find("{")
            end_idx = json_str.rfind("}") + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = json_str[start_idx:end_idx]
            
            event_data = json.loads(json_str)
            
            return {
                "success": True,
                "data": event_data
            }
            
        except json.JSONDecodeError as e:
            return {
                "success": False,
                "error": f"JSON ayrıştırma hatası: {e}",
                "raw": json_str
            }
    
    def create_reading_session(
        self,
        topic: str = None,
        date: str = None,
        time: str = "10:00",
        duration_hours: float = 1.0,
        author_name: str = None
    ) -> Dict[str, Any]:
        """Create a reading session event.
        
        Args:
            topic: Reading topic.
            date: Event date.
            time: Event time.
            duration_hours: Duration in hours.
            author_name: Author name for description.
            
        Returns:
            Dictionary with operation result.
        """
        author_name = author_name or config.AUTHOR_NAME
        
        title = f"{author_name} Okuma Seansı"
        if topic:
            title += f": {topic}"
        
        description = f"""{author_name} eserlerini okuma ve inceleme zamanı.

{f'Konu: {topic}' if topic else 'Genel okuma seansı'}

Bu etkinlik, {author_name} Eserleri Asistanı tarafından oluşturulmuştur.
"""
        
        return self.create_event(
            title=title,
            description=description,
            date=date,
            time=time,
            duration_hours=duration_hours
        )
