import os
import json
import requests
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from datetime import datetime
import logging
import random
import sqlite3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment variables
WHATSAPP_TOKEN = os.getenv('WHATSAPP_TOKEN')
WHATSAPP_PHONE_NUMBER_ID = os.getenv('WHATSAPP_PHONE_NUMBER_ID')
WEBHOOK_VERIFY_TOKEN = os.getenv('WEBHOOK_VERIFY_TOKEN')
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', None)  # Optional Gemini API key
HUMAN_CONTACT = os.getenv('HUMAN_CONTACT', '03328923360')

# Validate required environment variables
required_vars = ['WHATSAPP_TOKEN', 'WHATSAPP_PHONE_NUMBER_ID', 'WEBHOOK_VERIFY_TOKEN']
missing_vars = [var for var in required_vars if not os.getenv(var)]
if missing_vars:
    logger.error(f"⚠️ Missing required environment variables: {', '.join(missing_vars)}")
    raise EnvironmentError(f"Missing required environment variables: {', '.join(missing_vars)}")

# Check API keys
if not GROQ_API_KEY and not GEMINI_API_KEY:
    logger.warning("⚠️ Neither GROQ_API_KEY nor GEMINI_API_KEY found, using offline AI only")

# Validate WhatsApp token at startup
def validate_whatsapp_token():
    """Validate WhatsApp token by making a test API call"""
    try:
        session = create_session_with_retries()
        response = session.get(
            f"https://graph.facebook.com/v18.0/{WHATSAPP_PHONE_NUMBER_ID}",
            headers={'Authorization': f'Bearer {WHATSAPP_TOKEN}'},
            timeout=10
        )
        response.raise_for_status()
        logger.info("✅ WhatsApp token validated successfully")
    except requests.exceptions.HTTPError as e:
        logger.error(f"❌ Failed to validate WhatsApp token: {e.response.status_code} - {e.response.text}")
        if e.response.status_code == 401:
            logger.error("⚠️ 401 Unauthorized: Verify WHATSAPP_TOKEN in .env matches Meta for Developers access token")
    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Error validating WhatsApp token: {str(e)}")

# Initialize SQLite database
def init_db():
    conn = sqlite3.connect('conversations.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS conversations
                 (phone TEXT, role TEXT, content TEXT, timestamp TEXT)''')
    conn.commit()
    conn.close()

init_db()

# Create session with retries
def create_session_with_retries():
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount('https://', HTTPAdapter(max_retries=retries))
    return session

processed_messages = set()  # To prevent duplicate processing

def add_contact_message(message):
    """Add contact info message to every response"""
    contact_msg = f"\n\n📞 For more info, text {HUMAN_CONTACT}"
    # Remove any existing contact message to avoid duplicates
    if contact_msg in message:
        message = message.replace(contact_msg, '')
    return message + contact_msg

def get_ai_response_groq(message, conversation_history=None):
    """Get AI response using Groq API"""
    if not GROQ_API_KEY:
        logger.warning("❌ Groq API key missing, skipping Groq API")
        return None
    try:
        business_context = """You are an AI assistant for Smart Chatbot Solutions. 

RESPONSE RULES:
- Start each response with 1-2 relevant emojis
- Keep responses 2-3 sentences max
- Be professional but friendly
- Always relate to how chatbots help businesses
- Include pricing: 'Our custom WhatsApp AI chatbots are available for just 10,000 PKR!'
- Do not include any contact message or phone number in your response

ABOUT OUR BUSINESS:
- We create custom WhatsApp AI chatbots for businesses
- We help automate customer service, lead generation, and sales
- Services: Customer support bots, E-commerce bots, Appointment booking, FAQ automation
- We serve restaurants, retailers, healthcare, real estate, service businesses
- We offer setup, customization, and ongoing support

BENEFITS TO HIGHLIGHT:
- 24/7 availability saves costs
- Instant responses improve customer satisfaction
- Automation reduces workload
- Better lead capture and follow-up"""

        if conversation_history is None:
            conversation_history = []

        messages = [
            {"role": "system", "content": business_context},
            *conversation_history[-4:],
            {"role": "user", "content": message}
        ]

        session = create_session_with_retries()
        response = session.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": messages,
                "max_tokens": 200,
                "temperature": 0.7
            },
            timeout=15
        )

        response.raise_for_status()
        result = response.json()
        ai_response = result['choices'][0]['message']['content'].strip()
        logger.info("✅ Successfully used Groq API")
        return ai_response

    except requests.exceptions.RequestException as e:
        logger.warning(f"❌ Groq API error: {str(e)}")
        return None

def get_ai_response_gemini(message, conversation_history=None):
    """Get AI response using Google Gemini API (free tier)"""
    if not GEMINI_API_KEY:
        logger.warning("❌ GEMINI_API_KEY missing, skipping Gemini API")
        return None
    try:
        business_context = """You are an AI assistant for Smart Chatbot Solutions. 

RESPONSE RULES:
- Start each response with 1-2 relevant emojis
- Keep responses 2-3 sentences max
- Be professional but friendly
- Always relate to how chatbots help businesses
- Include pricing: 'Our custom WhatsApp AI chatbots are available for just 10,000 PKR!'
- Do not include any contact message or phone number in your response

ABOUT OUR BUSINESS:
- We create custom WhatsApp AI chatbots for businesses
- We help automate customer service, lead generation, and sales
- Services: Customer support bots, E-commerce bots, Appointment booking, FAQ automation
- We serve restaurants, retailers, healthcare, real estate, service businesses
- We offer setup, customization, and ongoing support

BENEFITS TO HIGHLIGHT:
- 24/7 availability saves costs
- Instant responses improve customer satisfaction
- Automation reduces workload
- Better lead capture and follow-up"""

        if conversation_history is None:
            conversation_history = []

        messages = [
            {"role": "system", "content": business_context},
            *conversation_history[-4:],
            {"role": "user", "content": message}
        ]

        session = create_session_with_retries()
        response = session.post(
            "https://api.google.ai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GEMINI_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "gemini-2.5-flash",
                "messages": messages,
                "max_tokens": 200,
                "temperature": 0.7
            },
            timeout=15
        )

        response.raise_for_status()
        result = response.json()
        ai_response = result['choices'][0]['message']['content'].strip()
        logger.info("✅ Successfully used Gemini API")
        return ai_response

    except requests.exceptions.RequestException as e:
        logger.warning(f"❌ Gemini API error: {str(e)}")
        return None

def get_smart_offline_response(message, conversation_history=None):
    """Advanced offline AI-like responses using keyword matching and context"""
    message_lower = message.lower()
    
    context_keywords = []
    if conversation_history:
        for msg in conversation_history[-3:]:
            if msg['role'] == 'user':
                context_keywords.extend(msg['content'].lower().split())
    
    business_keywords = {
        'pricing_specific': ['how much', 'what does it cost', 'price list', 'costs', 'expensive', 'cheap', 'budget'],
        'technical': ['integrate', 'api', 'setup', 'install', 'configure', 'technical', 'developer'],
        'benefits': ['why', 'benefit', 'advantage', 'worth it', 'roi', 'return', 'save money'],
        'comparison': ['vs', 'versus', 'compare', 'better than', 'different from', 'alternative'],
        'urgency': ['now', 'today', 'asap', 'immediately', 'urgent', 'quick'],
        'industry': ['restaurant', 'retail', 'healthcare', 'real estate', 'shop', 'store', 'clinic'],
    }
    
    contextual_responses = [
        "💰📈 Here's our pricing: Our custom WhatsApp AI chatbots are available for just 10,000 PKR! Perfect for small businesses, they automate customer service and boost sales 24/7.",
        "💵🚀 Our pricing is a steal at 10,000 PKR! This investment in our chatbots saves costs and increases customer satisfaction with instant responses."
    ]

    if any(keyword in message_lower for keyword in business_keywords['pricing_specific']):
        if 'detailed' in message_lower or 'breakdown' in message_lower:
            return random.choice(contextual_responses)
        return "💰📈 Our custom WhatsApp AI chatbots are available for just 10,000 PKR and pay for themselves with cost savings! Want more details?"

    elif any(keyword in message_lower for keyword in business_keywords['technical']):
        return random.choice([
            "⚙️🔧 Technical setup is easy with our chatbots, available for 10,000 PKR! We handle integration and customization to automate your business processes.",
            "🔧📱 For just 10,000 PKR, our chatbots offer seamless API integration and setup, transforming how you manage customer interactions."
        ])

    elif any(keyword in message_lower for keyword in business_keywords['benefits']):
        return random.choice([
            "🚀🌟 Our chatbots, priced at 10,000 PKR, save up to 70% on support costs with 24/7 availability! They also boost sales with automated follow-ups.",
            "💪📊 At 10,000 PKR, our chatbots deliver 300% ROI by reducing workload and enhancing customer satisfaction with instant responses."
        ])

    elif any(keyword in message_lower for keyword in business_keywords['industry']):
        industry = next((word for word in business_keywords['industry'] if word in message_lower), 'business')
        return f"🏪🌱 For just 10,000 PKR, our chatbots help {industry} businesses with orders and lead generation! Expect 40% fewer calls and 25% more conversions."

    elif any(keyword in message_lower for keyword in business_keywords['urgency']):
        return "⚡⏩ Get started today for 10,000 PKR with our chatbots! We can set up within 48 hours to automate your business—when’s a good time to start?"

    fallback_responses = {
        'greeting': [
            "🤖👋 Hi! Our custom WhatsApp AI chatbots, priced at 10,000 PKR, automate customer service and boost sales 24/7!",
            "👋🎯 Hello! For just 10,000 PKR, our chatbots transform how businesses handle customer interactions.",
            "🤖🌟 Hey there! Get our AI chatbots for 10,000 PKR to make customer service effortless!"
        ],
        'services': [
            "🔧🌐 For 10,000 PKR, we create chatbots for customer support and sales automation! What would you like to automate?",
            "⚡📞 At 10,000 PKR, our bots handle lead generation and bookings! Which service interests you?",
            "🚀🌍 For just 10,000 PKR, our chatbots tackle your biggest customer service challenges—tell me more!"
        ],
        'default': [
            "🤖📈 Thanks for reaching out! Our AI chatbots, at 10,000 PKR, provide instant customer service and increase sales.",
            "⚡🌱 We build chatbots for 10,000 PKR to serve your customers 24/7! What business challenge can we help you solve?",
            "🎯📊 For 10,000 PKR, our chatbots automate support and sales—ready to transform your business?"
        ]
    }
    
    if any(word in message_lower for word in ['hi', 'hello', 'hey', 'start']):
        return random.choice(fallback_responses['greeting'])
    elif any(word in message_lower for word in ['service', 'what do you do', 'features']):
        return random.choice(fallback_responses['services'])
    else:
        return random.choice(fallback_responses['default'])

def get_ai_response(message, conversation_history=None):
    """Get AI response using Groq, then Gemini, with offline fallback"""
    if conversation_history is None:
        conversation_history = []

    # Try Groq first
    response = get_ai_response_groq(message, conversation_history)
    if response:
        return add_contact_message(response)
    
    # Fall back to Gemini if Groq fails and Gemini key is available
    if GEMINI_API_KEY:
        response = get_ai_response_gemini(message, conversation_history)
        if response:
            return add_contact_message(response)
    
    logger.warning("⚠️ Both Groq and Gemini APIs failed, using offline AI")
    fallback_response = get_smart_offline_response(message, conversation_history)
    return add_contact_message(fallback_response)

def send_whatsapp_message(to, message):
    """Send message via WhatsApp Business API"""
    session = create_session_with_retries()
    try:
        url = f"https://graph.facebook.com/v18.0/{WHATSAPP_PHONE_NUMBER_ID}/messages"
        headers = {
            'Authorization': f'Bearer {WHATSAPP_TOKEN}',
            'Content-Type': 'application/json'
        }
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": message}
        }
        logger.info(f"Sending WhatsApp message to {to}: {json.dumps(payload, indent=2)}")
        response = session.post(url, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        logger.info(f"✅ Message sent successfully to {to}")
        return response.json()
    except requests.exceptions.HTTPError as e:
        logger.error(f"❌ HTTP error sending WhatsApp message to {to}: {e.response.status_code} - {e.response.text}")
        if e.response.status_code == 401:
            logger.error("⚠️ 401 Unauthorized: Verify WHATSAPP_TOKEN in .env matches Meta for Developers access token")
        return None
    except requests.exceptions.NameResolutionError as e:
        logger.error(f"❌ DNS resolution failed for graph.facebook.com: {str(e)}. Check network or DNS settings.")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Error sending WhatsApp message to {to}: {str(e)}")
        return None

def send_welcome_message_with_buttons(to):
    """Send welcome message with interactive buttons"""
    session = create_session_with_retries()
    try:
        url = f"https://graph.facebook.com/v18.0/{WHATSAPP_PHONE_NUMBER_ID}/messages"
        headers = {
            'Authorization': f'Bearer {WHATSAPP_TOKEN}',
            'Content-Type': 'application/json'
        }
        welcome_text = f"🤖🌟 Welcome to Smart Chatbot Solutions! Our custom AI chatbots, priced at 10,000 PKR, automate customer service and boost sales 24/7.\n\nHow can we help transform your business today?"
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "interactive",
            "interactive": {
                "type": "button",
                "body": {"text": welcome_text},
                "action": {
                    "buttons": [
                        {"type": "reply", "reply": {"id": "learn_more", "title": "📚 Learn More"}},
                        {"type": "reply", "reply": {"id": "pricing", "title": "💰 View Pricing"}},
                        {"type": "reply", "reply": {"id": "demo", "title": "🎯 Request Demo"}}
                    ]
                }
            }
        }
        logger.info(f"Sending welcome message with buttons to {to}: {json.dumps(payload, indent=2)}")
        response = session.post(url, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        logger.info(f"✅ Welcome message with buttons sent to {to}")
        return response.json()
    except requests.exceptions.HTTPError as e:
        logger.error(f"❌ HTTP error sending button message to {to}: {e.response.status_code} - {e.response.text}")
        if e.response.status_code == 401:
            logger.error("⚠️ 401 Unauthorized: Verify WHATSAPP_TOKEN in .env matches Meta for Developers access token")
        logger.info(f"Attempting fallback text message to {to}")
        fallback_response = send_whatsapp_message(to, f"🤖🌟 Welcome to Smart Chatbot Solutions! Our custom AI chatbots are 10,000 PKR and automate business tasks.\n\n📞 For more info, text {HUMAN_CONTACT}")
        return fallback_response
    except requests.exceptions.NameResolutionError as e:
        logger.error(f"❌ DNS resolution failed for graph.facebook.com: {str(e)}. Check network or DNS settings.")
        logger.info(f"Attempting fallback text message to {to}")
        fallback_response = send_whatsapp_message(to, f"🤖🌟 Welcome to Smart Chatbot Solutions! Our custom AI chatbots are 10,000 PKR and automate business tasks.\n\n📞 For more info, text {HUMAN_CONTACT}")
        return fallback_response
    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Error sending button message to {to}: {str(e)}")
        logger.info(f"Attempting fallback text message to {to}")
        fallback_response = send_whatsapp_message(to, f"🤖🌟 Welcome to Smart Chatbot Solutions! Our custom AI chatbots are 10,000 PKR and automate business tasks.\n\n📞 For more info, text {HUMAN_CONTACT}")
        return fallback_response

def handle_button_response(button_id, phone_number):
    """Handle button click responses"""
    responses = {
        "learn_more": f"🚀🌟 Smart Chatbot Solutions offers chatbots for 10,000 PKR to reduce response times and cut costs by 80%! Ready to see the benefits for your business?",
        "pricing": f"💰📈 Our pricing is 10,000 PKR for custom WhatsApp AI chatbots! This includes setup, automation, and 24/7 support—interested in a quote?",
        "demo": f"🎯🌐 Great choice! For 10,000 PKR, our demo shows live chatbot action and ROI—schedule your free demo now!",
        "customer_support": f"🎧🌱 For 10,000 PKR, our support chatbots handle 80% of inquiries automatically! Expect 300% ROI within months.",
        "ecommerce": f"🛒📦 At 10,000 PKR, our e-commerce chatbots boost sales by 25-40%! Which platform do you use?",
        "custom": f"⚙️🌍 For 10,000 PKR, we tailor chatbots for your industry! Share your challenges, and let’s get started."
    }
    response_text = responses.get(button_id, f"🤖🌟 Thanks for your interest! Our chatbots are 10,000 PKR and ready to help—how can I assist?")
    send_whatsapp_message(phone_number, response_text + f"\n\n📞 For more info, text {HUMAN_CONTACT}")

def get_conversation_history(phone):
    """Retrieve conversation history from SQLite"""
    conn = sqlite3.connect('conversations.db')
    c = conn.cursor()
    c.execute("SELECT role, content FROM conversations WHERE phone = ? ORDER BY timestamp DESC LIMIT 10", (phone,))
    history = [{"role": row[0], "content": row[1]} for row in c.fetchall()]
    conn.close()
    return history[::-1]

def save_conversation(phone, role, content):
    """Save conversation to SQLite"""
    conn = sqlite3.connect('conversations.db')
    c = conn.cursor()
    c.execute("INSERT INTO conversations (phone, role, content, timestamp) VALUES (?, ?, ?, ?)",
              (phone, role, content, datetime.now().isoformat()))
    c.execute("DELETE FROM conversations WHERE phone = ? AND rowid NOT IN (SELECT rowid FROM conversations WHERE phone = ? ORDER BY timestamp DESC LIMIT 10)",
              (phone, phone))
    conn.commit()
    conn.close()

@app.route('/webhook', methods=['GET'])
def verify_webhook():
    """Webhook verification endpoint"""
    mode = request.args.get('hub.mode')
    token = request.args.get('hub.verify_token')
    challenge = request.args.get('hub.challenge')
    
    logger.info(f"🔍 Verification attempt - Mode: {mode}, Token: {token}")
    if mode == 'subscribe' and token == WEBHOOK_VERIFY_TOKEN:
        logger.info('✅ Webhook verified successfully!')
        return challenge, 200
    logger.error('❌ Webhook verification failed')
    return 'Verification failed', 403

@app.route('/webhook', methods=['POST'])
def handle_webhook():
    """Handle incoming WhatsApp messages"""
    try:
        body = request.get_json()
        logger.info(f"Received payload: {json.dumps(body, indent=2)}")
        if body.get('object') == 'whatsapp_business_account':
            for entry in body.get('entry', []):
                for change in entry.get('changes', []):
                    if change.get('field') == 'messages':
                        value = change.get('value', {})
                        if 'messages' in value:
                            messages = value['messages']
                            for message in messages:
                                message_id = message.get('id')
                                if message_id in processed_messages:
                                    logger.info(f"Duplicate message ID {message_id} ignored")
                                    continue
                                processed_messages.add(message_id)
                                
                                phone_number = message.get('from')
                                message_type = message.get('type')
                                
                                # Send welcome message to new users
                                conversation_history = get_conversation_history(phone_number)
                                if not conversation_history:
                                    result = send_welcome_message_with_buttons(phone_number)
                                    if result is None:
                                        logger.warning(f"⚠️ Failed to send welcome message to {phone_number}, continuing processing")
                                
                                if message_type == 'text':
                                    message_body = message.get('text', {}).get('body', '')
                                    logger.info(f"📥 Received from {phone_number}: {message_body}")
                                    
                                    save_conversation(phone_number, "user", message_body)
                                    conversation_history = get_conversation_history(phone_number)
                                    ai_response = get_ai_response(message_body, conversation_history)
                                    save_conversation(phone_number, "assistant", ai_response)
                                    result = send_whatsapp_message(phone_number, add_contact_message(ai_response))
                                    if result is None:
                                        logger.warning(f"⚠️ Failed to send response to {phone_number}, continuing processing")
                                
                                elif message_type == 'voice':
                                    logger.info(f"HUMAN TAKEOVER TRIGGERED for {phone_number}")
                                    # No AI response or message sent for voice messages
                                
                                elif message_type == 'interactive':
                                    interactive = message.get('interactive', {})
                                    if interactive.get('type') == 'button_reply':
                                        button_id = interactive.get('button_reply', {}).get('id')
                                        logger.info(f"🔘 Button clicked: {button_id} by {phone_number}")
                                        handle_button_response(button_id, phone_number)
                        elif 'statuses' in value:
                            # Ignore status updates to avoid duplicates
                            logger.info(f"Ignoring status update for message ID: {value['statuses'][0]['id']}")
        
        return 'EVENT_RECEIVED', 200
    except Exception as e:
        logger.error(f"❌ Webhook processing error: {str(e)}")
        return 'EVENT_RECEIVED', 200  # Return 200 to avoid webhook retries

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    conn = sqlite3.connect('conversations.db')
    c = conn.cursor()
    c.execute("SELECT COUNT(DISTINCT phone) FROM conversations")
    active_conversations = c.fetchone()[0]
    conn.close()
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'active_conversations': active_conversations,
        'groq_api': bool(GROQ_API_KEY),
        'gemini_api': bool(GEMINI_API_KEY)
    }), 200

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get conversation statistics"""
    conn = sqlite3.connect('conversations.db')
    c = conn.cursor()
    c.execute("SELECT phone, COUNT(*), MAX(timestamp) FROM conversations GROUP BY phone")
    conversations = [
        {'phone': row[0], 'message_count': row[1], 'last_message': row[2]}
        for row in c.fetchall()
    ]
    conn.close()
    return jsonify({
        'total_conversations': len(conversations),
        'conversations': conversations
    }), 200

@app.route('/test-ai', methods=['GET'])
def test_ai():
    """Test AI response endpoint"""
    test_message = request.args.get('message', 'Hello, what do you do?')
    response = get_ai_response(test_message)
    return jsonify({
        'test_message': test_message,
        'ai_response': response,
        'timestamp': datetime.now().isoformat()
    }), 200

if __name__ == '__main__':
    logger.info("✅ All required environment variables are set")
    validate_whatsapp_token()  # Validate token at startup
    logger.info("🤖 WhatsApp AI Chatbot starting...")
    logger.info("📝 Endpoints: /webhook, /health, /stats, /test-ai")
    
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    if os.getenv('RAILWAY_ENVIRONMENT') or os.getenv('RENDER') or os.getenv('HEROKU'):
        app.run(host='0.0.0.0', port=port, debug=False)
    else:
        app.run(host='0.0.0.0', port=port, debug=debug)