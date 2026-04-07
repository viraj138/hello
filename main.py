# /// script
# requires-python = "==3.11.*"
# dependencies = [
#   "codewords-client==0.4.6",
#   "fastapi==0.116.1",
#   "openai==1.99.7",
# ]
# [tool.env-checker]
# env_vars = [
#   "PORT=8000",
#   "LOGLEVEL=INFO",
#   "CODEWORDS_API_KEY",
#   "CODEWORDS_RUNTIME_URI",
# ]
# ///

import asyncio
import json
from datetime import datetime, timedelta
from textwrap import dedent
from typing import Optional

from codewords_client import logger, run_service, AsyncCodewordsClient, redis_client
from fastapi import FastAPI, HTTPException, Request
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


async def composio_execute(tool_slug: str, arguments: dict) -> dict:
    """Execute a Composio tool via the CodeWords service-to-service pattern."""
    async with AsyncCodewordsClient() as client:
        resp = await client.run(
            service_id="composio",
            inputs={"tool_slug": tool_slug, "arguments": arguments},
        )
        return resp.json()

# ── Salon Config (loaded from Redis, seeded with defaults on first run) ───
DEFAULT_SERVICES = {
    "haircut": {"name": "Haircut", "price": 30, "duration_min": 30, "staff": ["Sarah"]},
    "hair_color": {"name": "Hair Color", "price": 80, "duration_min": 90, "staff": ["Sarah"]},
    "manicure": {"name": "Manicure", "price": 25, "duration_min": 30, "staff": ["Mike"]},
    "pedicure": {"name": "Pedicure", "price": 35, "duration_min": 45, "staff": ["Mike"]},
    "facial": {"name": "Facial", "price": 60, "duration_min": 60, "staff": ["Lisa"]},
    "swedish_massage": {"name": "Swedish Massage", "price": 90, "duration_min": 60, "staff": ["David"]},
    "deep_tissue_massage": {"name": "Deep Tissue Massage", "price": 110, "duration_min": 90, "staff": ["David"]},
}
DEFAULT_STAFF = {
    "Sarah": {"specialties": ["Hair"], "email": "sarah@salon.demo"},
    "Mike": {"specialties": ["Nails"], "email": "mike@salon.demo"},
    "Lisa": {"specialties": ["Skin Care"], "email": "lisa@salon.demo"},
    "David": {"specialties": ["Massage"], "email": "david@salon.demo"},
}
DEFAULT_UPSELL = {
    "haircut": ["hair_color", "facial"], "hair_color": ["haircut", "facial"],
    "manicure": ["pedicure"], "pedicure": ["manicure"],
    "facial": ["swedish_massage"], "swedish_massage": ["deep_tissue_massage", "facial"],
    "deep_tissue_massage": ["swedish_massage"],
}

async def load_salon_config() -> tuple[dict, dict, dict]:
    """Load salon config from Redis. Seeds defaults on first run."""
    try:
        async with redis_client() as (redis, ns):
            svcs_raw = await redis.get(f"{ns}:salon:services")
            staff_raw = await redis.get(f"{ns}:salon:staff")
            upsell_raw = await redis.get(f"{ns}:salon:upsell")
            if svcs_raw:
                return json.loads(svcs_raw), json.loads(staff_raw or "{}"), json.loads(upsell_raw or "{}")
            # First run: seed defaults
            await redis.set(f"{ns}:salon:services", json.dumps(DEFAULT_SERVICES))
            await redis.set(f"{ns}:salon:staff", json.dumps(DEFAULT_STAFF))
            await redis.set(f"{ns}:salon:upsell", json.dumps(DEFAULT_UPSELL))
    except Exception as e:
        logger.warning("Redis config load failed, using defaults", error=str(e))
    return DEFAULT_SERVICES, DEFAULT_STAFF, DEFAULT_UPSELL

# ── FastAPI Application ─────────────────────────────────────────
app = FastAPI(
    title="Salon Front Desk AI",
    description="AI-driven salon front desk: bookings, calendar sync, notifications, upsell, queue.",
    version="1.0.0",
)

# ── Pydantic Models ─────────────────────────────────────────────
class BookingRequest(BaseModel):
    """Customer booking request — natural language or structured."""
    customer_name: str = Field(..., description="Customer's full name")
    customer_email: str = Field("", description="Customer's email")
    customer_phone: str = Field("", description="Phone with country code, e.g. +1234567890")
    message: str = Field(..., description="Natural language request, e.g. 'Haircut tomorrow 2pm with Sarah'")
    action: str = Field("auto", description="'auto','book','cancel','reschedule','walkin','info'")

class AIIntent(BaseModel):
    """AI-extracted intent from customer message."""
    action: str = Field(..., description="book, cancel, reschedule, walkin, info")
    service_key: str = Field("", description="Key from salon menu")
    preferred_staff: str = Field("", description="Staff name")
    preferred_date: str = Field("", description="YYYY-MM-DD")
    preferred_time: str = Field("", description="HH:MM (24h)")
    booking_id_to_modify: str = Field("", description="Booking ID for cancel/reschedule")
    special_requests: str = Field("", description="Notes")

class BookingResponse(BaseModel):
    """Booking system response."""
    success: bool
    booking_id: str = ""
    message: str = ""
    calendar_event_id: str = ""
    upsell_suggestions: list[str] = []
    queue_position: int = 0
    notifications_sent: list[str] = []

# ── AI Intent Parser ────────────────────────────────────────────
async def parse_customer_intent(message: str, action_hint: str) -> AIIntent:
    logger.info("STEPLOG START parse_intent")
    client = AsyncOpenAI()
    now = datetime.now()
    services_list = "\n".join(
        f"- {k}: {v['name']} (${v['price']}, {v['duration_min']}min, staff: {', '.join(v['staff'])})"
        for k, v in DEFAULT_SERVICES.items()
    )
    staff_list = "\n".join(f"- {n}: {i['specialties']}" for n, i in DEFAULT_STAFF.items())
    system_prompt = dedent("""\
        You are a salon front desk AI. Parse the customer message into structured booking intent.
        Current date/time: {now}
        Available services:\n{services}
        Staff:\n{staff}
        Rules: detect action (book/cancel/reschedule/walkin/info), match service_key exactly,
        extract date YYYY-MM-DD and time HH:MM. If action_hint != 'auto', use it.
        For relative dates, calculate from current date. Leave empty if not specified.\
        """).format(now=now.isoformat(), services=services_list, staff=staff_list)
    response = await client.beta.chat.completions.parse(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Action hint: {action_hint}\nMessage: {message}"},
        ],
        response_format=AIIntent,
        reasoning_effort="minimal",
    )
    intent = response.choices[0].message.parsed
    logger.info("Parsed intent", action=intent.action, service=intent.service_key)
    return intent

# ── Calendar Operations (Composio) ──────────────────────────────
async def check_availability(date_str: str, time_str: str, duration_min: int) -> bool:
    logger.info("STEPLOG START check_availability")
    try:
        start = f"{date_str}T{time_str}:00"
        end_obj = datetime.fromisoformat(start) + timedelta(minutes=duration_min)
        end = end_obj.strftime("%Y-%m-%dT%H:%M:%S")
        result = await composio_execute(
            "GOOGLECALENDAR_FIND_FREE_SLOTS",
            {"calendar_id": "primary", "time_min": f"{start}Z", "time_max": f"{end}Z"},
        )
        if result.get("successful"):
            free = result.get("data", {}).get("free_slots", [])
            logger.info("Availability", available=len(free) > 0)
            return len(free) > 0
        return True
    except Exception as e:
        logger.warning("Availability check error", error=str(e))
        return True

async def create_calendar_event(intent: AIIntent, name: str, bid: str) -> str:
    logger.info("STEPLOG START create_calendar_event")
    svc = DEFAULT_SERVICES.get(intent.service_key, {})
    dur = svc.get("duration_min", 60)
    staff = intent.preferred_staff or (svc.get("staff", [""])[0])
    start = f"{intent.preferred_date}T{intent.preferred_time}:00"
    end_obj = datetime.fromisoformat(start) + timedelta(minutes=dur)
    end = end_obj.strftime("%Y-%m-%dT%H:%M:%S")
    result = await composio_execute(
        "GOOGLECALENDAR_CREATE_EVENT",
        {
            "calendar_id": "primary",
            "title": f"{svc.get('name','Appt')} - {name} [{bid}]",
            "start_datetime": f"{start}Z", "end_datetime": f"{end}Z",
            "description": f"Booking: {bid}\nCustomer: {name}\nService: {svc.get('name')}\nStaff: {staff}\n{intent.special_requests}",
        },
    )
    eid = result.get("data", {}).get("id", "") if result.get("successful") else ""
    logger.info("Calendar event", event_id=eid, success=result.get("successful"))
    return eid

# ── Notifications ───────────────────────────────────────────────
async def send_email(to: str, name: str, intent: AIIntent, bid: str) -> bool:
    logger.info("STEPLOG START send_email")
    if not to:
        return False
    svc = DEFAULT_SERVICES.get(intent.service_key, {})
    staff = intent.preferred_staff or svc.get("staff", [""])[0]
    body = dedent("""\
        Dear {name},\n\nYour appointment is confirmed!\n
        Booking ID: {bid}\nService: {svc_name} (${price})
        Date: {date}\nTime: {time}\nWith: {staff}\nDuration: {dur}min
        {special}\n\nPlease arrive 5 min early. Thank you!\
        """).format(
        name=name, bid=bid, svc_name=svc.get("name",""), price=svc.get("price",0),
        date=intent.preferred_date, time=intent.preferred_time, staff=staff,
        dur=svc.get("duration_min",60),
        special=f"Special: {intent.special_requests}" if intent.special_requests else "",
    )
    try:
        r = await composio_execute(
            "GMAIL_SEND_EMAIL",
            {"recipient_email": to,
             "subject": f"Salon Booking Confirmed: {svc.get('name','')} [{bid}]",
             "body": body},
        )
        return r.get("successful", False)
    except Exception as e:
        logger.error("Email failed", error=str(e))
        return False

async def send_whatsapp(phone: str, name: str, intent: AIIntent, bid: str) -> bool:
    logger.info("STEPLOG START send_whatsapp")
    if not phone:
        return False
    svc = DEFAULT_SERVICES.get(intent.service_key, {})
    staff = intent.preferred_staff or svc.get("staff", [""])[0]
    msg = (f"Hi {name}! Appointment confirmed:\n"
           f"Service: {svc.get('name')} (${svc.get('price',0)})\n"
           f"Date: {intent.preferred_date}\nTime: {intent.preferred_time}\n"
           f"With: {staff}\nID: {bid}\nSee you soon!")
    try:
        async with AsyncCodewordsClient() as client:
            resp = await client.run(
                service_id="whatsapp_trigger", path="/send_message",
                inputs={"to_phone_number": phone.lstrip("+"),
                        "message_type": "template", "template_name": "message",
                        "template_language": "en",
                        "template_components": [{"type": "body", "parameters": [
                            {"type": "text", "parameter_name": "message", "text": msg},
                            {"type": "text", "parameter_name": "number", "text": "Salon AI"}]}]},
            )
            resp.raise_for_status()
        return True
    except Exception as e:
        logger.error("WhatsApp failed", error=str(e))
        return False

async def notify_staff(intent: AIIntent, name: str, bid: str) -> bool:
    logger.info("STEPLOG START notify_staff")
    staff_name = intent.preferred_staff or DEFAULT_SERVICES.get(intent.service_key, {}).get("staff", [""])[0]
    info = DEFAULT_STAFF.get(staff_name)
    if not info:
        return False
    svc = DEFAULT_SERVICES.get(intent.service_key, {})
    body = (f"New appointment!\nID: {bid}\nCustomer: {name}\n"
            f"Service: {svc.get('name')}\nDate: {intent.preferred_date}\n"
            f"Time: {intent.preferred_time}\nDuration: {svc.get('duration_min',60)}min")
    try:
        r = await composio_execute(
            "GMAIL_SEND_EMAIL",
            {"recipient_email": info["email"],
             "subject": f"New Appt: {name} - {svc.get('name')} [{bid}]",
             "body": body},
        )
        return r.get("successful", False)
    except Exception as e:
        logger.error("Staff notify failed", error=str(e))
        return False

# ── Queue (Redis) ───────────────────────────────────────────────
async def add_walkin(name: str, service_key: str) -> int:
    logger.info("STEPLOG START add_walkin")
    async with redis_client() as (redis, ns):
        entry = json.dumps({"name": name, "service": service_key, "time": datetime.now().isoformat()})
        pos = await redis.rpush(f"{ns}:walkin_queue", entry)
        await redis.expire(f"{ns}:walkin_queue", 86400)
    return pos

# ── Client Records (Redis) ──────────────────────────────────────
async def save_record(bid: str, name: str, email: str, phone: str, intent: AIIntent) -> None:
    logger.info("STEPLOG START save_record")
    async with redis_client() as (redis, ns):
        rec = json.dumps({"booking_id": bid, "name": name, "email": email, "phone": phone,
                          "service": intent.service_key, "date": intent.preferred_date,
                          "time": intent.preferred_time, "staff": intent.preferred_staff,
                          "created": datetime.now().isoformat()})
        await redis.set(f"{ns}:booking:{bid}", rec, ex=2592000)
        await redis.lpush(f"{ns}:client:{name.lower().replace(' ','_')}", bid)

# ── Orchestrator ────────────────────────────────────────────────
async def process(req: BookingRequest) -> BookingResponse:
    logger.info("STEPLOG START orchestrate")
    salon_services, salon_staff, upsell_map = await load_salon_config()
    intent = await parse_customer_intent(req.message, req.action)

    if intent.action == "info":
        info = "\n".join(f"• {v['name']}: ${v['price']} ({v['duration_min']}min)" for v in salon_services.values())
        return BookingResponse(success=True, message=f"Our services:\n{info}")

    # Error case 1: unknown service key
    if intent.service_key and intent.service_key not in salon_services:
        raise HTTPException(status_code=404, detail=f"Service '{intent.service_key}' not found.")

    def _upsell(sk: str) -> list[str]:
        return [f"Add {salon_services[rk]['name']} for ${salon_services[rk]['price']}" for rk in upsell_map.get(sk, []) if rk in salon_services]

    if intent.action == "walkin":
        if not intent.service_key:
            raise HTTPException(status_code=422, detail="Please specify a service for the walk-in.")
        pos = await add_walkin(req.customer_name, intent.service_key)
        svc = salon_services.get(intent.service_key, {})
        return BookingResponse(success=True, queue_position=pos,
            message=f"Walk-in registered! Queue #{pos}. Est wait: ~{pos * svc.get('duration_min',30)}min.",
            upsell_suggestions=_upsell(intent.service_key))

    if intent.action == "book":
        # Error case 2: missing date or time
        if not intent.preferred_date or not intent.preferred_time:
            raise HTTPException(status_code=422, detail="Please specify both a date and time for your appointment.")
        svc = salon_services.get(intent.service_key, {})
        avail = await check_availability(intent.preferred_date, intent.preferred_time, svc.get("duration_min", 60))
        # Error case 3: slot unavailable
        if not avail:
            raise HTTPException(status_code=409, detail="That slot is unavailable. Please try another time.")
        bid = f"SAL{datetime.now().strftime('%Y%m%d%H%M%S')}"
        eid = await create_calendar_event(intent, req.customer_name, bid)
        await save_record(bid, req.customer_name, req.customer_email, req.customer_phone, intent)
        notifs = []
        e_ok, w_ok, s_ok = await asyncio.gather(
            send_email(req.customer_email, req.customer_name, intent, bid),
            send_whatsapp(req.customer_phone, req.customer_name, intent, bid),
            notify_staff(intent, req.customer_name, bid),
        )
        if e_ok: notifs.append("email")
        if w_ok: notifs.append("whatsapp")
        if s_ok: notifs.append("staff_email")
        staff = intent.preferred_staff or svc.get("staff", [""])[0]
        return BookingResponse(success=True, booking_id=bid, calendar_event_id=eid,
            message=f"Booked! {svc.get('name')} with {staff} on {intent.preferred_date} at {intent.preferred_time}. ID: {bid}",
            upsell_suggestions=_upsell(intent.service_key), notifications_sent=notifs)

    if intent.action == "cancel":
        return BookingResponse(success=True, message=f"Cancellation noted for {intent.booking_id_to_modify or 'N/A'}. Processing shortly.")

    if intent.action == "reschedule":
        return BookingResponse(success=True, message=f"Reschedule noted to {intent.preferred_date} {intent.preferred_time}. Confirming shortly.")

    # Error case 4: unrecognised action
    raise HTTPException(status_code=400, detail="Couldn't understand your request. Please include service, date, and time.")

@app.get("/services")
async def list_services():
    """Available salon services."""
    svcs, _, _ = await load_salon_config()
    return {"services": [{"key": k, **{x: v[x] for x in ["name","price","duration_min","staff"]}} for k, v in svcs.items()]}

# ── Endpoints ───────────────────────────────────────────────────
@app.post("/", response_model=BookingResponse)
async def main_endpoint(request: BookingRequest) -> BookingResponse:
    """Process a salon booking request."""
    logger.info("Processing request", customer=request.customer_name, action=request.action)
    return await process(request)

@app.post("/webhook")
async def webhook_handler(request: Request):
    """Webhook for website booking forms."""
    payload = await request.json()
    di = payload.get("defaultInputs", {})
    data = payload.get("payload", payload)
    req = BookingRequest(
        customer_name=data.get("customer_name", "Guest"),
        customer_email=data.get("customer_email", di.get("customer_email", "")),
        customer_phone=data.get("customer_phone", di.get("customer_phone", "")),
        message=data.get("message", data.get("service", "")),
        action=data.get("action", "book"),
    )
    result = await process(req)
    return {"status": "webhook_processed", "root_response": result.model_dump()}

@app.get("/queue")
async def get_queue():
    """Walk-in queue status."""
    q = []
    try:
        async with redis_client() as (redis, ns):
            for i, e in enumerate(await redis.lrange(f"{ns}:walkin_queue", 0, -1)):
                d = json.loads(e); d["position"] = i + 1; q.append(d)
    except Exception as e:
        logger.error("Queue error", error=str(e))
    return {"queue": q, "total": len(q)}

if __name__ == "__main__":
    run_service(app)
