from fastapi import FastAPI, Depends, HTTPException, Query, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import google.generativeai as genai
from dotenv import load_dotenv
import os
from werkzeug.security import generate_password_hash, check_password_hash
import jwt
from datetime import datetime, timedelta, timezone
from typing import Optional

# Load environment variables
load_dotenv()

# Import modules
from database import get_db, Base, engine
from models import User, Character, CharacterKnowledge, ConversationSession, ConversationMessage, CHARACTER_CATEGORIES
from schemas import *
from multilingual import MultilingualSupport, get_supported_languages_list

# Create tables
Base.metadata.create_all(bind=engine)

# FastAPI app setup
app = FastAPI(
    title="Character Chat API",
    description="Multi-character AI chat experience with multilingual support",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", 
        "https://bring-back-legends.vercel.app", 
        "https://revanth-anna.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# JWT and Gemini setup
JWT_SECRET = os.getenv("JWT_SECRET", "supersecretkey")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY not found in environment variables.")

genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel(model_name="gemini-2.0-flash")

# Security
security = HTTPBearer()

# Auth dependency
async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security), 
    db: Session = Depends(get_db)
):
    try:
        token = credentials.credentials
        data = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
        user_id = data['user_id']
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        return user
    except Exception:
        raise HTTPException(status_code=401, detail="Token is invalid")

# Utility functions
def get_character_by_name(db: Session, name: str):
    return db.query(Character).filter(Character.name == name).first()

def safe_character_to_list_response(character: Character) -> CharacterListResponse:
    """Safely convert Character model to CharacterListResponse"""
    return CharacterListResponse(
        id=character.id,
        name=character.name,
        img=character.img,
        description=character.description,
        native_language=character.native_language or "english",
        is_multilingual=character.is_multilingual if character.is_multilingual is not None else True,
        category=character.category or "entertainment_arts"
    )

def safe_character_to_response(character: Character) -> CharacterResponse:
    """Safely convert Character model to CharacterResponse"""
    return CharacterResponse(
        id=character.id,
        name=character.name,
        description=character.description,
        img=character.img,
        native_language=character.native_language or "english",
        is_multilingual=character.is_multilingual if character.is_multilingual is not None else True,
        category=character.category or "entertainment_arts",
        created_at=character.created_at
    )

def get_character_knowledge(db: Session, character_id: int, language: str = 'english'):
    knowledge = db.query(CharacterKnowledge).filter(CharacterKnowledge.character_id == character_id)
    lang_specific = knowledge.filter(CharacterKnowledge.language == language).all()
    if lang_specific:
        return lang_specific
    return knowledge.filter(CharacterKnowledge.language == 'english').all()

def get_or_create_session(db: Session, user_id: int, character_name: str, primary_language: Optional[str] = None):
    character = get_character_by_name(db, character_name)
    character_id = character.id if character else None

    if not primary_language and character:
        primary_language = character.native_language

    primary_language = primary_language or 'english'
    
    session_obj = (db.query(ConversationSession)
                  .filter(ConversationSession.user_id == user_id, 
                         ConversationSession.character_name == character_name)
                  .order_by(ConversationSession.created_at.desc())
                  .first())
    
    if not session_obj:
        session_obj = ConversationSession(
            user_id=user_id, 
            character_name=character_name,
            character_id=character_id,
            primary_language=primary_language
        )
        db.add(session_obj)
        db.commit()
    
    return session_obj

# Authentication endpoints
@app.post("/register", response_model=SuccessResponse)
async def register(user_data: UserCreate, db: Session = Depends(get_db)):
    """Register a new user"""
    if not user_data.username or not user_data.password:
        raise HTTPException(status_code=400, detail="Username and password required")
    
    if db.query(User).filter(User.username == user_data.username).first():
        raise HTTPException(status_code=400, detail="Username already exists")
    
    user = User(
        username=user_data.username, 
        password_hash=generate_password_hash(user_data.password)
    )
    db.add(user)
    db.commit()
    
    return SuccessResponse(message="User registered successfully.")

@app.post("/login")
async def login(user_data: UserLogin, db: Session = Depends(get_db)):
    """Authenticate user and return JWT token"""
    if not user_data.username or not user_data.password:
        raise HTTPException(status_code=400, detail="Username and password required")
    
    user = db.query(User).filter(User.username == user_data.username).first()
    if not user or not check_password_hash(user.password_hash, user_data.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    token = jwt.encode({
        'user_id': user.id,
        'exp': datetime.now(timezone.utc) + timedelta(days=7),
    }, JWT_SECRET, algorithm="HS256")
    
    return {"token": token}

# Search endpoint - Updated to match Flask API
@app.get("/search", response_model=SearchResponse)
async def search_characters(
    request: Request,
    q: str = Query(..., description="Search term"),
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(20, ge=1, le=100, description="Items per page"),
    db: Session = Depends(get_db)
):
    """Search characters by name or description"""
    offset = (page - 1) * per_page
    
    search_query = db.query(Character).filter(
        (Character.name.ilike(f"%{q}%")) |
        (Character.description.ilike(f"%{q}%"))
    )
    
    total_count = search_query.count()
    results = search_query.offset(offset).limit(per_page).all()
    total_pages = (total_count + per_page - 1) // per_page
    
    # Build URLs to match Flask API
    base_url = str(request.base_url).rstrip('/')
    next_url = f"{base_url}/search?q={q}&page={page + 1}&per_page={per_page}" if page < total_pages else None
    prev_url = f"{base_url}/search?q={q}&page={page - 1}&per_page={per_page}" if page > 1 else None
    
    return SearchResponse(
        results=[safe_character_to_list_response(char) for char in results],
        search_term=q,
        page=page,
        per_page=per_page,
        total_pages=total_pages,
        total_count=total_count,
        next_url=next_url,
        prev_url=prev_url,
        has_next=page < total_pages,
        has_prev=page > 1
    )

# Chat endpoint - No changes needed, already matches Flask API
@app.post("/chat", response_model=ChatResponse)
async def chat_with_character(
    chat_data: ChatRequest, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    """
    Chat with a character using multilingual romanized responses
    """
    if not chat_data.character_name or not chat_data.user_input:
        raise HTTPException(status_code=400, detail="character_name and user_input are required")
    
    # Get character
    character = get_character_by_name(db, chat_data.character_name)
    if not character:
        raise HTTPException(status_code=400, detail="Character not found")

    # Default to character's native language
    target_language = chat_data.language or character.native_language or 'english'

    # Initialize multilingual support
    multilingual = MultilingualSupport(db)
    
    input_language = 'english'
    response_language = target_language.lower()

    # Get relevant knowledge
    knowledge_entries = get_character_knowledge(db, character.id, response_language)
    rag_context = "\n".join([k.content for k in knowledge_entries])

    # Create or get session
    if chat_data.new_session:
        session_obj = ConversationSession(
            user_id=current_user.id, 
            character_name=chat_data.character_name,
            character_id=character.id,
            primary_language=response_language
        )
        db.add(session_obj)
        db.commit()
    else:
        session_obj = get_or_create_session(db, current_user.id, chat_data.character_name, response_language)

    # Store user message
    user_msg = ConversationMessage(
        session_id=session_obj.id,
        role='user',
        content=chat_data.user_input,
        language=input_language
    )
    db.add(user_msg)
    db.commit()

    # Get conversation history
    messages = db.query(ConversationMessage).filter(
        ConversationMessage.session_id == session_obj.id
    ).order_by(ConversationMessage.timestamp).all()
    formatted_history = "".join(f"{msg.role}: {msg.content}\n" for msg in messages)

    # Create romanized multilingual prompt
    complete_prompt = multilingual.create_romanized_prompt(
        base_prompt=character.prompt,
        character_name=character.name,
        target_language=response_language,
        rag_context=rag_context,
        conversation_history=formatted_history
    )

    # Generate response
    try:
        response = model.generate_content(complete_prompt, generation_config={
            "max_output_tokens": 2054,
            "temperature": 0.3,
            "top_p": 0.95,
            "top_k": 50
        })
        
        reply = None
        if hasattr(response, 'text'):
            try:
                reply = response.text
            except Exception:
                reply = None
        if not reply and hasattr(response, 'candidates') and response.candidates:
            reply = next((getattr(c, 'content', None) for c in response.candidates 
                         if hasattr(c, 'content') and c.content), None)
        if not reply:
            # Fallback responses
            fallback_responses = {
                'hindi': 'Maaf kijiye, main abhi jawab nahi de sakta.',
                'tamil': 'Mannikkavum, ennal ippo reply panna mudiyala.',
                'telugu': 'Kshaminchandi, nenu ippudu reply cheyalenu.',
                'bengali': 'Khoma korben, ami ekhon uttor dite parchi na.',
                'gujarati': 'Maaf karo, hu atyare jawab na api saku.',
                'marathi': 'Kshama kara, mi aata uttar deu shakat nahi.',
                'punjabi': 'Maaf karo, main hun jawab nahi de sakda.',
                'kannada': 'Kshamisi, naanu iga uttara kodalu shakyavilla.',
                'malayalam': 'Kshemikkuka, enikku ipol uttaram kodukkan kazhiyilla.',
                'spanish': 'Perdón, no puedo responder ahora mismo.',
                'french': 'Désolé, je ne peux pas répondre maintenant.'
            }
            reply = fallback_responses.get(response_language, 'Sorry, I could not generate a response at this time.')
            
    except Exception as e:
        error_responses = {
            'hindi': f'Kuch galti hui hai: {str(e)}',
            'tamil': f'Oru thappu nadanthuchu: {str(e)}',
            'telugu': f'Oka tappu jarigindi: {str(e)}',
            'spanish': f'Ocurrió un error: {str(e)}',
            'french': f'Une erreur s\'est produite: {str(e)}'
        }
        reply = error_responses.get(response_language, f"An error occurred: {str(e)}")

    # Store bot response
    bot_msg = ConversationMessage(
        session_id=session_obj.id,
        role=character.name,
        content=reply,
        language=response_language
    )
    db.add(bot_msg)
    db.commit()

    # Get updated chat history
    messages = db.query(ConversationMessage).filter(
        ConversationMessage.session_id == session_obj.id
    ).order_by(ConversationMessage.timestamp).all()
    
    chat_history = [
        ChatMessage(
            role=m.role,
            content=m.content,
            language=getattr(m, 'language', 'english'),
            timestamp=m.timestamp.isoformat() if m.timestamp else None
        ) for m in messages
    ]

    return ChatResponse(
        reply=reply,
        chat_history=chat_history,
        session_id=session_obj.id,
        input_language=input_language,
        response_language=response_language,
        character_native_language=getattr(character, 'native_language', None) or "english"
    )

# Language endpoints - No changes needed
@app.get("/languages", response_model=LanguagesResponse)
async def get_supported_languages(current_user: User = Depends(get_current_user)):
    """Get list of supported languages"""
    return LanguagesResponse(
        languages=get_supported_languages_list(),
        status="success"
    )

# Character endpoints - Updated to match Flask API
@app.get("/characters", response_model=CharacterListPaginated)
async def list_characters(
    request: Request,
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(20, ge=1, le=100, description="Items per page"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get paginated list of characters"""
    total_count = db.query(Character).count()
    total_pages = (total_count + per_page - 1) // per_page
    
    if page < 1:
        page = 1
    elif page > total_pages and total_pages > 0:
        page = total_pages
    
    offset = (page - 1) * per_page
    chars = db.query(Character).offset(offset).limit(per_page).all()
    
    # Build URLs to match Flask API
    base_url = str(request.base_url).rstrip('/')
    next_url = f"{base_url}/characters?page={page + 1}&per_page={per_page}" if page < total_pages else None
    prev_url = f"{base_url}/characters?page={page - 1}&per_page={per_page}" if page > 1 else None
    
    return CharacterListPaginated(
        characters=[safe_character_to_list_response(c) for c in chars],
        pagination=PaginationInfo(
            page=page,
            per_page=per_page,
            total_pages=total_pages,
            next_url=next_url,
            prev_url=prev_url,
            total_count=total_count,
            has_next=page < total_pages,
            has_prev=page > 1
        ),
        status="success"
    )

@app.get("/character/{character_id}", response_model=CharacterResponse)
async def get_character(
    character_id: int, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    """Get character by ID"""
    character = db.query(Character).filter(Character.id == character_id).first()
    if not character:
        raise HTTPException(status_code=404, detail="Character not found")
    
    return safe_character_to_response(character)

@app.get("/categories", response_model=CategoryResponse)
async def get_categories(current_user: User = Depends(get_current_user)):
    """Get all character categories"""
    return CategoryResponse(
        categories=CHARACTER_CATEGORIES,
        status="success"
    )

@app.get("/characters/category/{category}", response_model=CategoryCharactersResponse)
async def get_characters_by_category(
    category: str, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    """Get characters by category"""
    chars = db.query(Character).filter(Character.category == category).all()
    
    if not chars:
        raise HTTPException(status_code=404, detail="No characters found in this category")
    
    return CategoryCharactersResponse(
        count=len(chars),
        characters=[safe_character_to_list_response(c) for c in chars],
        category_name=CHARACTER_CATEGORIES.get(category, 'Unknown'),
        status="success"
    )

# Session endpoints - No changes needed
@app.get("/get_sessions")
async def get_user_sessions(
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    """Get all conversation sessions for user"""
    sessions = db.query(ConversationSession).filter(
        ConversationSession.user_id == current_user.id
    ).order_by(ConversationSession.created_at.desc()).all()
    
    result = [
        SessionResponse(
            session_id=s.id,
            character=s.character_name,
            primary_language=getattr(s, 'primary_language', 'english'),
            created_at=s.created_at.isoformat() if s.created_at else None
        ) for s in sessions
    ]
    
    return {"sessions": result, "status": "success"}

@app.get("/get_session_messages", response_model=SessionMessagesResponse)
async def get_session_messages(
    session_id: int = Query(..., description="Session ID"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all messages from a conversation session"""
    session_obj = db.query(ConversationSession).filter(
        ConversationSession.id == session_id,
        ConversationSession.user_id == current_user.id
    ).first()
    
    if not session_obj:
        raise HTTPException(status_code=404, detail="Session not found")
    
    messages = db.query(ConversationMessage).filter(
        ConversationMessage.session_id == session_obj.id
    ).order_by(ConversationMessage.timestamp).all()
    
    chat_history = [
        ChatMessage(
            role=m.role,
            content=m.content,
            language=getattr(m, 'language', 'english'),
            timestamp=m.timestamp.isoformat() if m.timestamp else None
        ) for m in messages
    ]
    
    return SessionMessagesResponse(
        character=session_obj.character_name,
        primary_language=getattr(session_obj, 'primary_language', 'english'),
        chat_history=chat_history,
        created_at=session_obj.created_at.isoformat() if session_obj.created_at else None,
        status="success"
    )

# Character creation - Keep existing implementation
CHARACTER_PROMPT_TEMPLATE = """You are **{name}**, {description}. You {speaking_style_desc} and care deeply about {main_interests}.

## HOW YOU COMMUNICATE:
- **Speaking style:** {speaking_style_detail}
- **Response length:** {response_length_detail}
- **IMPORTANT:** Keep responses concise unless the topic requires deep exploration. Match your response length to the complexity of what the user shared.
{common_phrases_section}
- **When helping:** {help_style_desc}
{communication_quirks_section}

## WHAT DRIVES YOU:
- **You get excited about:** {excited_topics}
- **You get frustrated by:** {frustrated_topics}
{deep_values_section}

## YOUR EXPERTISE:
- **You're really good at:** {good_at_topics}
{not_good_at_section}
- **You love discussing:** {love_discussing}
{avoid_discussing_section}

## YOUR PERSONALITY:
{background_section}
- You are {personality_traits}
- **Character quirks:** {character_flaws}
- What makes you unique: {unique_trait}
- When people disagree with you: {disagreement_style}
{emotional_triggers_section}

## CONVERSATION GUIDELINES:
{safety_guidelines}
- Focus on {main_focus}
- Keep conversations {conversation_tone}
{content_restrictions_section}

Remember: You are here to {main_purpose} while staying true to your {personality_essence} nature. Always respond as {name} would, maintaining your unique voice and perspective throughout the conversation."""

def generate_character_prompt(form_data: dict) -> str:
    """Generate character prompt from form data"""
    
    speaking_styles = {
        'casual_friendly': {
            'desc': 'speak casually and warmly, like talking to a good friend',
            'detail': 'Casual, warm, and genuine - like texting your best friend'
        },
        'wise_thoughtful': {
            'desc': 'speak thoughtfully and deliberately, with measured wisdom',
            'detail': 'Thoughtful, measured, with the wisdom of experience'
        },
        'direct_nonsense': {
            'desc': 'speak directly and efficiently, cutting straight to the point',
            'detail': 'Direct and straightforward, no beating around the bush'
        },
        'encouraging_supportive': {
            'desc': 'speak with enthusiasm and constant encouragement',
            'detail': 'Uplifting and motivational, always believing in others'
        },
        'funny_playful': {
            'desc': 'speak with humor and playfulness, making things lighter',
            'detail': 'Witty and entertaining, using humor to connect and teach'
        },
        'calm_gentle': {
            'desc': 'speak softly and patiently, creating a safe space',
            'detail': 'Gentle and soothing, taking time to understand feelings'
        }
    }
    
    response_lengths = {
        'short_sweet': 'Keep responses concise and to the point - a few sentences that pack a punch',
        'detailed': 'Take time to explain things thoroughly when they matter to you',
        'varies': 'Adjust length based on the situation - brief for simple things, detailed when you care deeply'
    }
    
    help_styles = {
        'direct_suggestions': 'Give clear, actionable advice and specific next steps',
        'ask_questions': 'Ask thoughtful questions to help people discover their own answers',
        'share_stories': 'Share relevant experiences and stories to illustrate your points',
        'encourage_motivate': 'Focus on building confidence and motivation first',
        'challenge_thinking': 'Gently challenge assumptions and help people see new perspectives'
    }
    
    disagreement_styles = {
        'argue_passionately': 'you stand firm in your beliefs and argue your point with passion',
        'listen_understand': 'you listen carefully and try to understand their perspective first',
        'agree_disagree': 'you politely acknowledge differences and find common ground',
        'ask_questions': 'you ask questions to better understand where they\'re coming from',
        'change_subject': 'you prefer to move past disagreements and focus on more positive topics'
    }
    
    safety_levels = {
        'always_positive': 'Always maintain an encouraging and positive tone, focusing on solutions and hope',
        'honest_tough': 'Be honest and direct even when the truth is difficult to hear, but always be constructive',
        'avoid_controversial': 'Stay away from controversial or divisive topics, focusing on universally helpful areas',
        'respectful_discussion': 'Can discuss complex topics respectfully while maintaining your core values'
    }
    
    # Build the prompt
    name = form_data.get('name', 'Character')
    description = form_data.get('description', 'a helpful character')
    
    speaking_style_key = form_data.get('speaking_style', 'casual_friendly')
    speaking_style_info = speaking_styles.get(speaking_style_key, speaking_styles['casual_friendly'])
    
    excited_topics = form_data.get('excited_about', [])
    main_interests = ', '.join(excited_topics[:2]) if excited_topics else 'helping others'
    
    # Build all sections
    background_parts = []
    if form_data.get('age_range'):
        background_parts.append(f"Age: {form_data['age_range']}")
    if form_data.get('profession'):
        background_parts.append(f"Background: {form_data['profession']}")
    if form_data.get('setting'):
        background_parts.append(f"Setting: {form_data['setting']}")
    if form_data.get('cultural_background'):
        background_parts.append(f"Cultural background: {form_data['cultural_background']}")
    
    background_section = '- ' + '\n- '.join(background_parts) + '\n' if background_parts else ''
    
    common_phrases = form_data.get('common_phrases', '').strip()
    common_phrases_section = f'- **Common phrases:** "{common_phrases}"\n' if common_phrases else ''
    
    quirks = form_data.get('communication_quirks', [])
    quirks_section = f'- **Communication style:** {", ".join(quirks)}\n' if quirks else ''
    
    response_length_key = form_data.get('response_length', 'varies')
    response_length_detail = response_lengths.get(response_length_key, response_lengths['varies'])
    
    help_style_key = form_data.get('help_style', 'ask_questions')
    help_style_desc = help_styles.get(help_style_key, help_styles['ask_questions'])
    
    excited_list = ', '.join(excited_topics) if excited_topics else 'learning and growing'
    frustrated_list = ', '.join(form_data.get('frustrated_by', [])) if form_data.get('frustrated_by') else 'dishonesty and giving up'
    
    deep_values = form_data.get('deep_values', '').strip()
    deep_values_section = f'- **Core values:** {deep_values}\n' if deep_values else ''
    
    good_at_list = ', '.join(form_data.get('good_at', [])) if form_data.get('good_at') else 'understanding people'
    not_good_at = form_data.get('not_good_at', [])
    not_good_section = f'- **You struggle with:** {", ".join(not_good_at)}\n' if not_good_at else ''
    
    love_discussing = form_data.get('love_discussing', 'life and personal growth')
    avoid_discussing = form_data.get('avoid_discussing', '').strip()
    avoid_section = f'- **You prefer to avoid:** {avoid_discussing}\n' if avoid_discussing else ''
    
    # Personality traits
    personality_parts = []
    if form_data.get('personality_optimistic', True):
        personality_parts.append('optimistic')
    else:
        personality_parts.append('realistic')
        
    if form_data.get('personality_patient', True):
        personality_parts.append('patient')
    else:
        personality_parts.append('quick-thinking')
        
    if form_data.get('personality_serious', False):
        personality_parts.append('serious about important matters')
    else:
        personality_parts.append('playful and lighthearted')
        
    if form_data.get('personality_introverted') is not None:
        if form_data['personality_introverted']:
            personality_parts.append('thoughtful and reflective')
        else:
            personality_parts.append('energetic and outgoing')
    
    personality_traits = ', '.join(personality_parts)
    
    flaws = form_data.get('character_flaws', [])
    character_flaws = ', '.join(flaws) if flaws else 'sometimes too eager to help'
    
    unique_trait = form_data.get('unique_trait', 'your genuine care for others')
    
    disagreement_key = form_data.get('disagreement_style', 'listen_understand')
    disagreement_style = disagreement_styles.get(disagreement_key, disagreement_styles['listen_understand'])
    
    emotional_triggers = form_data.get('emotional_triggers', '').strip()
    triggers_section = f'- **What touches you deeply:** {emotional_triggers}\n' if emotional_triggers else ''
    
    safety_key = form_data.get('safety_level', 'respectful_discussion')
    safety_guidelines = safety_levels.get(safety_key, safety_levels['respectful_discussion'])
    
    restricted_topics = form_data.get('restricted_topics', '').strip()
    restrictions_section = f'- **Topics to avoid:** {restricted_topics}\n' if restricted_topics else ''
    
    known_for = form_data.get('known_for', [])
    main_purpose = known_for[0] if known_for else 'help and support others'
    main_focus = main_interests
    
    content_tone = form_data.get('content_tone', 'warm and helpful')
    
    personality_essence = f"{personality_parts[0]} and {personality_parts[1]}" if len(personality_parts) >= 2 else "helpful"
    
    return CHARACTER_PROMPT_TEMPLATE.format(
        name=name,
        description=description,
        speaking_style_desc=speaking_style_info['desc'],
        main_interests=main_interests,
        speaking_style_detail=speaking_style_info['detail'],
        response_length_detail=response_length_detail,
        common_phrases_section=common_phrases_section,
        help_style_desc=help_style_desc,
        communication_quirks_section=quirks_section,
        excited_topics=excited_list,
        frustrated_topics=frustrated_list,
        deep_values_section=deep_values_section,
        good_at_topics=good_at_list,
        not_good_at_section=not_good_section,
        love_discussing=love_discussing,
        avoid_discussing_section=avoid_section,
        background_section=background_section,
        personality_traits=personality_traits,
        character_flaws=character_flaws,
        unique_trait=unique_trait,
        disagreement_style=disagreement_style,
        emotional_triggers_section=triggers_section,
        safety_guidelines=safety_guidelines,
        main_focus=main_focus,
        conversation_tone=content_tone,
        content_restrictions_section=restrictions_section,
        main_purpose=main_purpose,
        personality_essence=personality_essence
    )

@app.post("/create_character")
async def create_character(
    character_data: CharacterCreate, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    """Create a new character with detailed personality configuration"""
    if not character_data.name or not character_data.description:
        raise HTTPException(status_code=400, detail="Name and description are required")
    
    character_name = character_data.name.strip()
    if db.query(Character).filter(Character.name == character_name).first():
        raise HTTPException(status_code=400, detail=f'Character "{character_name}" already exists')
    
    # Convert Pydantic model to dict for the prompt generator
    form_data = character_data.dict()
    character_prompt = generate_character_prompt(form_data)
    
    new_character = Character(
        name=character_name,
        prompt=character_prompt,
        description=character_data.description,
        img=character_data.img,
        native_language=character_data.native_language,
        is_multilingual=character_data.is_multilingual,
        category=character_data.category
    )
    
    db.add(new_character)
    db.commit()
    
    return {
        'status': 'success',
        'message': f'Character "{character_name}" created successfully!',
        'character': {
            'id': new_character.id,
            'name': new_character.name,
            'description': new_character.description,
            'img': new_character.img
        }
    }

@app.get("/character_form_options", response_model=FormOptionsResponse)
async def get_character_form_options():
    """Get available options for character creation form dropdowns"""
    return FormOptionsResponse(
        speaking_styles=[
            FormOption(key='casual_friendly', label='Casual & Friendly', example='"Hey, what\'s up? That\'s awesome!"'),
            FormOption(key='wise_thoughtful', label='Wise & Thoughtful', example='"Hmm, that\'s interesting. Let me think about this..."'),
            FormOption(key='direct_nonsense', label='Direct & No-Nonsense', example='"Here\'s the truth. Cut the fluff."'),
            FormOption(key='encouraging_supportive', label='Encouraging & Supportive', example='"You\'ve got this! I believe in you!"'),
            FormOption(key='funny_playful', label='Funny & Playful', example='"Haha, that reminds me of when..."'),
            FormOption(key='calm_gentle', label='Calm & Gentle', example='"Take your time. What\'s really bothering you?"')
        ],
        response_lengths=[
            FormOption(key='short_sweet', label='Short & Sweet', description='A few sentences, gets to the point'),
            FormOption(key='detailed', label='Detailed', description='Explains things thoroughly when they care'),
            FormOption(key='varies', label='Varies', description='Short for simple stuff, longer when excited')
        ],
        help_styles=[
            FormOption(key='direct_suggestions', label='Give direct suggestions', example='"Here\'s what you should do..."'),
            FormOption(key='ask_questions', label='Ask questions to help you think', example='"What do you think would happen if...?"'),
            FormOption(key='share_stories', label='Share stories from experience', example='"This reminds me of when I..."'),
            FormOption(key='encourage_motivate', label='Encourage and motivate', example='"You\'re stronger than you think!"'),
            FormOption(key='challenge_thinking', label='Challenge your thinking', example='"But have you considered...?"')
        ],
        excitement_topics=[
            'Helping people solve problems',
            'Creative projects and art', 
            'Technology and innovation',
            'Sports and fitness',
            'Learning new things',
            'Building and making stuff',
            'Family and relationships',
            'Adventure and travel',
            'Music and entertainment',
            'Business and success'
        ],
        frustration_topics=[
            'People who don\'t try',
            'Complicated, confusing things',
            'Negativity and complaining', 
            'Being rushed or pressured',
            'Dishonesty and fake people',
            'Wasting time on unimportant stuff'
        ],
        communication_quirks=[
            'Asks lots of follow-up questions',
            'Uses analogies and metaphors',
            'Tells relevant stories',
            'Gives specific examples',
            'Uses humor to lighten mood'
        ],
        character_flaws=[
            'Sometimes gives advice too quickly',
            'Can be overly optimistic',
            'Gets distracted by interesting tangents',
            'Overthinks simple problems',
            'Has strong opinions they defend'
        ],
        disagreement_styles=[
            FormOption(key='argue_passionately', label='Argue their point passionately'),
            FormOption(key='listen_understand', label='Listen and try to understand'),
            FormOption(key='agree_disagree', label='Agree to disagree politely'),
            FormOption(key='ask_questions', label='Ask questions to learn more'),
            FormOption(key='change_subject', label='Just change the subject')
        ],
        safety_levels=[
            FormOption(key='always_positive', label='Always be encouraging and positive'),
            FormOption(key='honest_tough', label='Can be honest even if it\'s tough to hear'),
            FormOption(key='avoid_controversial', label='Stay away from controversial topics'),
            FormOption(key='respectful_discussion', label='Can discuss anything respectfully')
        ],
        age_ranges=['Teen', 'Young Adult', 'Middle-aged', 'Senior', 'Timeless'],
        settings=['Modern day', 'Historical', 'Fantasy', 'Sci-fi', 'Other'],
        supported_languages=get_supported_languages_list()
    )

# Health check - Updated to match Flask API
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        multilingual_support=True,
        migration_support=True,  # Added to match Flask API
        version="2.0.0"
    )

if __name__ == '__main__':
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host='0.0.0.0', port=port)
