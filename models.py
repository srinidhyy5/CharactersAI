from sqlalchemy import Column, Integer, String, Text, Boolean, TIMESTAMP, ForeignKey, func
from sqlalchemy.orm import relationship
from database import Base

CHARACTER_CATEGORIES = {
    'entertainment_arts': 'Entertainment & Arts',
    'leaders_historical': 'Leaders & Historical', 
    'sports_champions': 'Sports Champions',
    'innovators_visionaries': 'Innovators & Visionaries',
    'spiritual_social': 'Spiritual & Social',
    'fictional_anime': 'Fictional & Anime'
}

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    sessions = relationship("ConversationSession", back_populates="user")

class Character(Base):
    __tablename__ = "characters"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    prompt = Column(Text, nullable=False)
    img = Column(String(255))
    description = Column(Text)
    native_language = Column(String(50), nullable=True, default='english')
    is_multilingual = Column(Boolean, default=True, nullable=False)
    category = Column(String(50), nullable=True, default='entertainment_arts', index=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    knowledge_entries = relationship("CharacterKnowledge", back_populates="character")
    sessions = relationship("ConversationSession", back_populates="character_obj")

class CharacterKnowledge(Base):
    __tablename__ = "character_knowledge"
    
    id = Column(Integer, primary_key=True, index=True)
    character_id = Column(Integer, ForeignKey("characters.id"), nullable=False, index=True)
    content = Column(Text, nullable=False)
    language = Column(String(50), default='english', nullable=False, index=True)
    embedding = Column(Text)  # Optional: for future vector search
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    character = relationship("Character", back_populates="knowledge_entries")

class ConversationSession(Base):
    __tablename__ = "conversation_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    character_name = Column(String(50), nullable=False, index=True)
    character_id = Column(Integer, ForeignKey("characters.id"), index=True)
    primary_language = Column(String(50), default='english', nullable=False, index=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    user = relationship("User", back_populates="sessions")
    character_obj = relationship("Character", back_populates="sessions")
    messages = relationship("ConversationMessage", back_populates="session")

class ConversationMessage(Base):
    __tablename__ = "conversation_messages"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("conversation_sessions.id"), nullable=False, index=True)
    role = Column(String(50), nullable=False)  # 'user' or character name
    content = Column(Text, nullable=False)
    language = Column(String(50), default='english', nullable=False, index=True)
    timestamp = Column(TIMESTAMP, server_default=func.now(), nullable=False)
    
    # Relationships
    session = relationship("ConversationSession", back_populates="messages")