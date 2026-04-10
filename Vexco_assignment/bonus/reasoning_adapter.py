"""
Plug-and-play reasoning adapter that dynamically selects reasoning strategy
based on query type

Architecture:
- Query Classifier: Detects question type (math, legal, code, scientific, general)
- Reasoning Modules: Specialized strategies for each type
- Router: Directs query to appropriate module
- Confidence Scoring: Measures classification certainty
"""

from enum import Enum
from typing import Dict, Any, Callable, List, Tuple, Optional
from dataclasses import dataclass, field
import re
from datetime import datetime

class QueryType(Enum):
    """Supported query types for reasoning adaptation"""
    MATH = "math"
    LEGAL = "legal"
    GENERAL = "general"
    CODE = "code"
    SCIENTIFIC = "scientific"

@dataclass
class ReasoningContext:
    """Context object containing query information and metadata"""
    query: str
    query_type: QueryType
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.metadata:
            self.metadata = {"timestamp": datetime.now().isoformat()}

class ReasoningAdapter:
    """
    Dynamic reasoning adapter that routes queries to specialized reasoning modules
    
    Design Principles:
    1. Plug-and-Play: New reasoning modules can be registered dynamically
    2. Confidence-based: Uses confidence scores for ambiguous queries
    3. Extensible: Easy to add new query types and reasoning strategies
    4. Fallback: Graceful degradation to general reasoning
    
    Usage:
        adapter = ReasoningAdapter()
        result = adapter.reason("What is 2+2?")
        print(result['result'])
    """
    
    def __init__(self):
        """Initialize adapter with default reasoning modules"""
        # Register reasoning modules
        self.reasoning_modules: Dict[QueryType, Callable] = {}
        self._register_default_modules()
        
        # Query classifiers (ordered by specificity)
        self.classifiers: List[Tuple[Callable, QueryType]] = [
            (self._is_math_query, QueryType.MATH),
            (self._is_code_query, QueryType.CODE),
            (self._is_legal_query, QueryType.LEGAL),
            (self._is_scientific_query, QueryType.SCIENTIFIC),
        ]
        
        # Default fallback
        self.default_type = QueryType.GENERAL
        
        # Confidence threshold for routing
        self.confidence_threshold = 0.3
    
    def _register_default_modules(self):
        """Register default reasoning strategies"""
        self.reasoning_modules[QueryType.MATH] = self._math_reasoning
        self.reasoning_modules[QueryType.LEGAL] = self._legal_reasoning
        self.reasoning_modules[QueryType.GENERAL] = self._general_reasoning
        self.reasoning_modules[QueryType.CODE] = self._code_reasoning
        self.reasoning_modules[QueryType.SCIENTIFIC] = self._scientific_reasoning
    
    def register_module(self, query_type: QueryType, reasoning_func: Callable):
        """
        Register a new reasoning module dynamically
        
        Args:
            query_type: Type of query this module handles
            reasoning_func: Function that implements reasoning logic
        """
        self.reasoning_modules[query_type] = reasoning_func
        print(f"Registered reasoning module for {query_type.value}")
    
    def register_classifier(self, classifier: Callable, query_type: QueryType):
        """
        Register a new query classifier
        
        Args:
            classifier: Function that returns (is_match, confidence)
            query_type: Type to assign if classifier matches
        """
        self.classifiers.append((classifier, query_type))
    
    def _is_math_query(self, query: str) -> Tuple[bool, float]:
        """
        Detect mathematical questions
        
        Patterns:
        - Arithmetic operations
        - "What is X?" style questions
        - Calculation keywords
        """
        math_patterns = [
            r'\d+\s*[\+\-\*/]\s*\d+',  # Arithmetic: 2+2, 5*3, etc.
            r'what is.*\?',  # "What is X?"
            r'calculate|compute|solve|equation',
            r'how many|how much',
            r'percent|percentage|ratio|proportion',
            r'square root|power|exponent|cube',
            r'sum|difference|product|quotient',
            r'average|mean|median|mode'
        ]
        
        query_lower = query.lower()
        matches = sum(1 for pattern in math_patterns if re.search(pattern, query_lower))
        
        # Calculate confidence based on number of matches
        confidence = min(matches / len(math_patterns), 1.0)
        is_match = matches >= 2 or (matches >= 1 and any(c.isdigit() for c in query))
        
        return is_match, confidence
    
    def _is_legal_query(self, query: str) -> Tuple[bool, float]:
        """
        Detect legal questions
        
        Patterns:
        - Legal terminology
        - Contract language
        - Rights and obligations
        """
        legal_patterns = [
            r'law|legal|attorney|court|judge|jury',
            r'contract|agreement|terms|conditions|clause',
            r'rights|obligations|liability|damages|compensation',
            r'statute|regulation|compliance|jurisdiction|ordinance',
            r'plaintiff|defendant|lawsuit|litigation|trial',
            r'constitutional|amendment|bill|act|code',
            r'legal\s+(document|advice|opinion|matter)'
        ]
        
        query_lower = query.lower()
        matches = sum(1 for pattern in legal_patterns if re.search(pattern, query_lower))
        
        confidence = min(matches / len(legal_patterns), 1.0)
        is_match = matches >= 1
        
        return is_match, confidence
    
    def _is_code_query(self, query: str) -> Tuple[bool, float]:
        """
        Detect programming/code questions
        
        Patterns:
        - Programming languages
        - Code structure
        - Debugging terms
        """
        code_patterns = [
            r'function|class|method|variable|object',
            r'python|java|javascript|typescript|go|rust|c\+\+|sql',
            r'code|program|script|application|software',
            r'debug|error|exception|bug|fix|issue',
            r'algorithm|data structure|array|list|dict|set',
            r'api|endpoint|request|response|http',
            r'git|github|repository|commit|branch|merge',
            r'framework|library|package|module|import'
        ]
        
        query_lower = query.lower()
        matches = sum(1 for pattern in code_patterns if re.search(pattern, query_lower))
        
        confidence = min(matches / len(code_patterns), 1.0)
        is_match = matches >= 1 or '```' in query  # Code block indicator
        
        return is_match, confidence
    
    def _is_scientific_query(self, query: str) -> Tuple[bool, float]:
        """
        Detect scientific questions
        
        Patterns:
        - Scientific method
        - Research terminology
        - Scientific fields
        """
        scientific_patterns = [
            r'research|study|experiment|hypothesis|theory',
            r'scientific|method|evidence|peer review|publication',
            r'physics|chemistry|biology|astronomy|geology',
            r'data|analysis|statistics|causation|correlation',
            r'molecule|cell|gene|protein|organism|species',
            r'climate|environment|ecosystem|biodiversity',
            r'quantum|relativity|thermodynamics|mechanics'
        ]
        
        query_lower = query.lower()
        matches = sum(1 for pattern in scientific_patterns if re.search(pattern, query_lower))
        
        confidence = min(matches / len(scientific_patterns), 1.0)
        is_match = matches >= 1
        
        return is_match, confidence
    
    def classify_query(self, query: str) -> ReasoningContext:
        """
        Classify query type and return reasoning context
        
        Args:
            query: User query string
            
        Returns:
            ReasoningContext with classified type and confidence
        """
        best_type = self.default_type
        best_confidence = 0.0
        
        for classifier, query_type in self.classifiers:
            is_match, confidence = classifier(query)
            if is_match and confidence > best_confidence:
                best_type = query_type
                best_confidence = confidence
        
        # If confidence is very low, fall back to general
        if best_confidence < self.confidence_threshold:
            best_type = QueryType.GENERAL
        
        return ReasoningContext(
            query=query,
            query_type=best_type,
            confidence=best_confidence,
            metadata={
                "classification_confidence": best_confidence,
                "threshold_used": self.confidence_threshold
            }
        )
    
    def reason(self, query: str, context: Optional[ReasoningContext] = None) -> Dict[str, Any]:
        """
        Apply appropriate reasoning strategy based on query type
        
        Args:
            query: User query
            context: Optional pre-computed reasoning context
            
        Returns:
            Dictionary with reasoning result and metadata
        """
        if context is None:
            context = self.classify_query(query)
        
        # Get reasoning module, fallback to general if not found
        reasoning_func = self.reasoning_modules.get(
            context.query_type,
            self.reasoning_modules[QueryType.GENERAL]
        )
        
        # Apply reasoning
        result = reasoning_func(query, context)
        
        return {
            "query": query,
            "query_type": context.query_type.value,
            "confidence": context.confidence,
            "reasoning_strategy": reasoning_func.__name__,
            "result": result,
            "reasoning_chain": self._get_reasoning_chain(context.query_type),
            "metadata": context.metadata
        }
    
    def _math_reasoning(self, query: str, context: ReasoningContext) -> str:
        """Step-by-step mathematical reasoning"""
        return f"""
[🔢 MATH REASONING MODE]

Problem: {query}

Reasoning Approach:
1. 📝 Parse the problem to identify:
   - Known variables and constants
   - Unknown values to solve for
   - Mathematical operations needed

2. 📐 Formulate equation(s):
   - Translate word problem into mathematical notation
   - Set up variables and relationships

3. 🔄 Solve step by step:
   - Apply order of operations (PEMDAS)
   - Show each calculation clearly
   - Maintain units and precision

4. ✅ Verify solution:
   - Check if answer makes sense
   - Plug back into original equation
   - Consider alternative approaches

Note: For complex problems, consider breaking into smaller sub-problems.
        """
    
    def _legal_reasoning(self, query: str, context: ReasoningContext) -> str:
        """Structured legal reasoning with IRAC framework"""
        return f"""
[⚖️ LEGAL REASONING MODE]

Query: {query}

IRAC Framework:

I - ISSUE:
• What is the legal question being asked?
• What specific area of law applies?

R - RULE:
• Identify relevant statutes, regulations, or case law
• Note applicable legal standards and tests
• Consider jurisdiction and venue

A - APPLICATION:
• Apply rules to the specific facts provided
• Consider analogous cases or precedents
• Identify potential counter-arguments
• Evaluate strength of different interpretations

C - CONCLUSION:
• Synthesize analysis into clear answer
• Note any assumptions made
• Identify areas requiring legal consultation

⚠️ Disclaimer: This is an AI reasoning simulation. For actual legal advice, consult a qualified attorney.
        """
    
    def _general_reasoning(self, query: str, context: ReasoningContext) -> str:
        """General semantic reasoning with retrieval"""
        return f"""
[💡 GENERAL REASONING MODE]

Query: {query}

Reasoning Process:

1. 🎯 Understand Core Question:
   • What is the user really asking?
   • Identify key entities and relationships

2. 🔍 Retrieve Relevant Information:
   • Search knowledge base for related concepts
   • Identify relevant facts and context

3. 🧠 Synthesize Response:
   • Connect retrieved information to question
   • Consider multiple perspectives
   • Evaluate information quality

4. 📝 Formulate Answer:
   • Provide clear, direct response
   • Note any uncertainties or assumptions
   • Suggest follow-up if needed

Note: Using general knowledge and semantic understanding.
        """
    
    def _code_reasoning(self, query: str, context: ReasoningContext) -> str:
        """Code-specific reasoning with execution planning"""
        return f"""
[💻 CODE REASONING MODE]

Problem: {query}

Development Process:

1. 📋 Requirements Analysis:
   • Input/Output specifications
   • Constraints and edge cases
   • Performance requirements

2. 🏗️ Design:
   • Choose appropriate data structures
   • Plan algorithm steps
   • Consider time/space complexity

3. 🔧 Implementation: