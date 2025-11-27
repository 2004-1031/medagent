"""
EHR Agent - Main agent using smolagents framework with three retrieval tools
"""
import sys
from pathlib import Path
from typing import List, Dict, Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from smolagents import CodeAgent, InferenceClientModel, OpenAIServerModel

# Try to import LiteLLMModel, provide helpful error if missing
try:
    from smolagents import LiteLLMModel
except ImportError as e:
    if 'litellm' in str(e).lower():
        raise ImportError(
            "LiteLLMModel requires litellm. Please install it:\n"
            "  pip install litellm\n"
            "Or use model_type='inference_client' instead."
        ) from e
    raise

# Import VisitWebpageTool for webpage browsing
try:
    from smolagents import VisitWebpageTool
except ImportError:
    VisitWebpageTool = None

# Flag to use OpenAI client directly (bypasses litellm issues)
USE_OPENAI_DIRECT = True  # Set to False to use LiteLLMModel

from ehr_agent_tools import DenseRetrievalTool, SparseRetrievalTool, TavilyWebSearchTool, StructuredQueryTool
from ehr_agent_tools.config import OPENAI_BASE_URL, OPENAI_API_KEY, DEFAULT_AGENT_MODEL, API_KEYS


def normalize_model_name(model_name: str) -> str:
    """
    Normalize model name for LiteLLM compatibility.
    Adds provider prefix if needed for models that require it.
    
    Args:
        model_name: Original model name
        
    Returns:
        Normalized model name with provider prefix if needed
    """
    # If model name already has a provider prefix (contains '/'), return as is
    if '/' in model_name:
        return model_name
    
    # Since we're using an OpenAI-compatible proxy API (OPENAI_BASE_URL),
    # we need to use 'openai/' prefix for LiteLLM to recognize it as an OpenAI-compatible model
    # This tells LiteLLM to use OpenAI API format, even for non-OpenAI models
    model_mapping = {
        'DeepSeek-V3': 'openai/DeepSeek-V3',
        'deepseek-v3': 'openai/DeepSeek-V3',
        'DeepSeek-V2': 'openai/DeepSeek-V2',
        'deepseek-v2': 'openai/DeepSeek-V2',
        'DeepSeek-V1': 'openai/DeepSeek-V1',
        'deepseek-v1': 'openai/DeepSeek-V1',
    }
    
    # Check if model needs provider prefix
    normalized = model_mapping.get(model_name)
    if normalized:
        return normalized
    
    # For standard OpenAI models (gpt-4, gpt-3.5-turbo), return as is
    # LiteLLM will handle them correctly
    return model_name


class EHRAgent:
    """EHR Agent with dense, sparse, structured query, and web search capabilities"""
    
    def __init__(self, model_name: str = None, model_type: str = "litellm", 
                 mode: str = "medagent", load_embedding: bool = True):
        """
        Initialize EHR Agent
        
        Args:
            model_name: Name of the model to use (e.g., 'gpt-3.5-turbo', 'gpt-4', 'gpt-4o')
            model_type: Type of model ('litellm' or 'inference_client')
            mode: Agent mode - one of:
                - 'llm': Pure LLM only, no tools
                - 'llm_rag': LLM + RAG tools (dense, sparse, structured query)
                - 'llm_web': LLM + Web search only
                - 'medagent': LLM + RAG + Web search (full MedAgent)
                - 'agentic': Agentic RAG - LLM decides whether to use tools
            load_embedding: Whether to load embedding model immediately (default: True)
                          If False, embedding model will be loaded lazily when needed
        """
        # Use default model if not specified
        if model_name is None:
            model_name = DEFAULT_AGENT_MODEL
        
        # Normalize model name for LiteLLM compatibility
        normalized_model_name = normalize_model_name(model_name)
        
        self.mode = mode.lower()
        self.load_embedding = load_embedding
        
        # Initialize tools based on mode
        tools = []
        
        if self.mode in ['llm_rag', 'medagent']:
            # RAG tools: dense, sparse, structured query
            if load_embedding:
                self.dense_tool = DenseRetrievalTool()
                self.dense_tool.setup()  # Initialize immediately
            else:
                self.dense_tool = DenseRetrievalTool()  # Will be initialized lazily
            self.sparse_tool = SparseRetrievalTool()
            self.structured_tool = StructuredQueryTool()
            tools.extend([self.dense_tool, self.sparse_tool, self.structured_tool])
        else:
            self.dense_tool = None
            self.sparse_tool = None
            self.structured_tool = None
        
        if self.mode in ['llm_web', 'medagent', 'agentic']:
            # Web search tool with RAG reranking
            # Pass dense_tool for reranking if available
            dense_for_reranking = self.dense_tool if self.mode in ['medagent', 'agentic'] else None
            self.web_tool = TavilyWebSearchTool(
                dense_retriever=dense_for_reranking,
                enable_reranking=(dense_for_reranking is not None)
            )
            tools.append(self.web_tool)
            
            # Add VisitWebpageTool for browsing specific URLs
            # This allows the agent to visit URLs found through web search
            if VisitWebpageTool is not None:
                self.visit_webpage_tool = VisitWebpageTool()
                tools.append(self.visit_webpage_tool)
            else:
                self.visit_webpage_tool = None
        else:
            self.web_tool = None
            self.visit_webpage_tool = None
        
        # Agentic mode: LLM decides whether to use tools (two-stage decision)
        if self.mode == 'agentic':
            # Initialize RAG tools - they will be available but LLM decides when to use them
            if self.dense_tool is None:
                if load_embedding:
                    self.dense_tool = DenseRetrievalTool()
                    self.dense_tool.setup()
                else:
                    self.dense_tool = DenseRetrievalTool()  # Will be initialized lazily
            if self.sparse_tool is None:
                self.sparse_tool = SparseRetrievalTool()
            if self.structured_tool is None:
                self.structured_tool = StructuredQueryTool()
            
            # Update web_tool to use dense_retriever for reranking
            if self.web_tool and self.dense_tool:
                self.web_tool.dense_retriever = self.dense_tool
                self.web_tool.enable_reranking = True
            
            # For agentic mode, we use a two-stage approach:
            # Stage 1: LLM evaluates if tools are needed (without tools available)
            # Stage 2: If tools are needed, provide them and let LLM use them
            # This prevents unnecessary tool usage when LLM can answer directly
            agentic_instructions = (
                "You are an intelligent medical assistant with access to multiple tools. "
                "You have the autonomy to decide when to use tools and when to answer directly.\n\n"
                
                "CRITICAL DECISION FRAMEWORK - TWO-STAGE APPROACH:\n"
                "STAGE 1: EVALUATE THE QUESTION\n"
                "Before using any tools, carefully evaluate:\n"
                "1. Can I answer this question confidently using ONLY my training knowledge?\n"
                "   - Consider: Is this a well-established medical fact?\n"
                "   - Consider: Am I confident about the answer without external information?\n"
                "   - Consider: Is this a common medical scenario I know well?\n"
                "   → If YES: Answer directly WITHOUT using any tools (preferred approach)\n"
                "   → If NO or UNCERTAIN: Proceed to use tools\n\n"
                
                "STAGE 2: SELECT APPROPRIATE TOOLS (only if needed)\n"
                "If you determined tools are needed, choose the right tool(s):\n"
                "   a) Need specific medical cases, detailed clinical information, textbook knowledge?\n"
                "      → Use RAG tools: textbook_dense_retrieval, textbook_sparse_retrieval, or structured_query\n"
                "   b) Need latest guidelines, recent research, current protocols, information not in textbooks?\n"
                "      → Use web search: tavily_web_search\n"
                "   c) Need both types of information?\n"
                "      → Use both RAG and web search tools\n\n"
                
                "DECISION GUIDELINES - WHEN TO ANSWER DIRECTLY (NO TOOLS):\n"
                "- General medical facts and well-established knowledge\n"
                "- Common conditions and their typical presentations\n"
                "- Basic physiology and pathophysiology\n"
                "- Standard diagnostic criteria you're confident about\n"
                "- Treatment protocols that are well-established\n"
                "- When you have high confidence in your answer\n\n"
                
                "DECISION GUIDELINES - WHEN TO USE TOOLS:\n"
                "- Specific patient cases requiring detailed clinical information\n"
                "- Questions about rare conditions or unusual presentations\n"
                "- Information that may have changed recently (use web search)\n"
                "- Need for textbook references or structured data queries\n"
                "- When you're uncertain and need to verify information\n"
                "- Complex scenarios requiring multiple information sources\n\n"
                
                "IMPORTANT PRINCIPLES:\n"
                "1. PREFER DIRECT ANSWERS: If you can answer confidently without tools, do so directly.\n"
                "   This is more efficient and avoids potential noise from irrelevant tool results.\n"
                "2. USE TOOLS JUDICIOUSLY: Only use tools when truly necessary for accuracy or completeness.\n"
                "3. EVALUATE TOOL RESULTS: When using tools, carefully evaluate retrieved information.\n"
                "   If tool results are not helpful or irrelevant, rely on your knowledge instead.\n"
                "4. AVOID OVER-RELIANCE: Don't use tools just because they're available.\n"
                "   Trust your training knowledge when you're confident.\n\n"
                
                "CRITICAL CODE GENERATION RULES:\n"
                "1. When writing Python code, ALWAYS wrap all text content from search results, web pages, "
                "or any external sources in proper string literals (use quotes: 'text' or \"text\").\n"
                "2. NEVER include raw HTML tags, XML fragments, incomplete code snippets, or any unquoted text "
                "in your Python code blocks.\n"
                "3. If you need to process content that contains special characters like '<', '>', '/', etc., "
                "ensure it is properly quoted as a string.\n"
                "4. Before including any code in a code block, verify it is valid Python syntax.\n"
                "5. When extracting information from search results, always assign it to variables with proper "
                "string quoting, never directly embed unquoted text in your code."
            )
            # For agentic mode, include all tools but with instructions to use them judiciously
            all_tools = []
            if self.dense_tool:
                all_tools.append(self.dense_tool)
            if self.sparse_tool:
                all_tools.append(self.sparse_tool)
            if self.structured_tool:
                all_tools.append(self.structured_tool)
            if self.web_tool:
                all_tools.append(self.web_tool)
            if self.visit_webpage_tool:
                all_tools.append(self.visit_webpage_tool)
            
            tools = all_tools
            custom_instructions = agentic_instructions
        else:
            # For non-agentic modes (llm_rag, llm_web, medagent), use standard instructions
            custom_instructions = (
                "CRITICAL CODE GENERATION RULES:\n"
                "1. When writing Python code, ALWAYS wrap all text content from search results, web pages, "
                "or any external sources in proper string literals (use quotes: 'text' or \"text\").\n"
                "2. NEVER include raw HTML tags, XML fragments, incomplete code snippets, or any unquoted text "
                "in your Python code blocks.\n"
                "3. If you need to process content that contains special characters like '<', '>', '/', etc., "
                "ensure it is properly quoted as a string.\n"
                "4. Before including any code in a code block, verify it is valid Python syntax.\n"
                "5. When extracting information from search results, always assign it to variables with proper "
                "string quoting, never directly embed unquoted text in your code."
            )
        
        # Initialize model with API configuration
        if model_type == "litellm":
            # CRITICAL FIX: Use OpenAI client directly to avoid litellm's model_dump issues
            # with non-standard API endpoints (like Apifox)
            if USE_OPENAI_DIRECT:
                print(f"   Using OpenAI client directly (bypassing litellm) for compatibility")
                # Use API key from config file directly to override environment variable
                # This ensures we use the correct key for the new API endpoint
                # Priority: API_KEYS config (from file) > OPENAI_API_KEY (may come from env)
                api_key = API_KEYS.get("OPENAI_API_KEY") or OPENAI_API_KEY
                api_base = API_KEYS.get("OPENAI_BASE_URL") or OPENAI_BASE_URL
                self.model = OpenAIServerModel(
                    model_id=model_name,  # Use original model name without prefix
                    api_base=api_base,
                    api_key=api_key
                )
            else:
                # Use API key from config file directly to override environment variable
                # Priority: API_KEYS config (from file) > OPENAI_API_KEY (may come from env)
                api_key = API_KEYS.get("OPENAI_API_KEY") or OPENAI_API_KEY
                api_base = API_KEYS.get("OPENAI_BASE_URL") or OPENAI_BASE_URL
                self.model = LiteLLMModel(
                    model_id=normalized_model_name,
                    api_base=api_base,
                    api_key=api_key
                )
        elif model_type == "inference_client":
            self.model = InferenceClientModel(model_id=model_name)
        else:
            raise ValueError(f"Unknown model type: {model_type}. Use 'litellm' or 'inference_client'")
        
        # Create agent with selected tools
        if self.mode == 'llm':
            # Pure LLM mode: directly use model without agent framework
            self.agent = None
        else:
            # Agent mode with tools
            # Use markdown code blocks (```) instead of <code></code> to avoid conflicts
            # with conversation content that might contain code-like text
            # Add custom instructions to prevent syntax errors from raw content in code
            # (custom_instructions is set above based on mode)
            self.agent = CodeAgent(
                tools=tools,
                model=self.model,
                max_steps=15,
                code_block_tags="markdown",  # Use ```python ``` instead of <code></code>
                instructions=custom_instructions
            )
    
    def run(self, query: str, conversation_history: Optional[List[Dict[str, str]]] = None) -> str:
        """
        Run agent with a query or conversation history
        
        Args:
            query: Query string (can be single question or formatted multi-turn conversation)
            conversation_history: Optional list of messages in format [{"role": "user", "content": "..."}, ...]
                                 If provided, will be used instead of parsing query string
        
        Returns:
            Agent response as string
        """
        if conversation_history:
            # Use provided conversation history
            # For multi-turn conversations, format as a single query string
            # that includes all previous context
            # IMPORTANT: Format carefully to avoid conflicts with CodeAgent's code block tags
            formatted_parts = []
            
            # Add instruction for code generation to avoid syntax errors
            if self.mode != 'llm' and len(conversation_history) > 1:
                formatted_parts.append(
                    "IMPORTANT: When writing Python code, ensure all text content from search results "
                    "or web content is properly quoted as strings. Never include raw HTML tags or "
                    "incomplete code fragments in your Python code. Always use proper string literals."
                )
            
            for i, msg in enumerate(conversation_history):
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                if content:
                    # Format with clear separators to avoid code block tag conflicts
                    if i == 0:
                        # First message: provide context header
                        if len(conversation_history) > 1:
                            formatted_parts.append("=== Conversation History ===")
                    role_label = 'User' if role == 'user' else 'Assistant'
                    # Use a clear separator that won't conflict with code tags
                    formatted_parts.append(f"[{role_label}]: {content}")
            # Add separator before the final query
            if len(conversation_history) > 1:
                formatted_parts.append("=== Current Question ===")
            query = "\n\n".join(formatted_parts)
        
        if self.mode == 'llm':
            # Pure LLM: directly generate response
            # For multi-turn, include conversation history in messages
            if conversation_history:
                messages = conversation_history.copy()
            else:
                messages = [{"role": "user", "content": query}]
            response = self.model.generate(messages)
            return response.content if hasattr(response, 'content') else str(response)
        elif self.mode == 'agentic':
            # Agentic mode: Two-stage decision making
            # Stage 1: Let LLM decide if tools are needed (without tools)
            # Stage 2: If tools are needed, use them; otherwise answer directly
            
            # Stage 1: Quick decision prompt (no tools available)
            # Ask LLM to evaluate and either answer directly or indicate need for tools
            decision_prompt = (
                f"{query}\n\n"
                "EVALUATION: Can you answer this question confidently using ONLY your training knowledge?\n"
                "If YES: Provide your answer directly.\n"
                "If NO or UNCERTAIN: Start your response with exactly '[NEED_TOOLS]' then explain why tools are needed.\n"
                "Be honest - if you're confident, answer directly. Only request tools if truly necessary."
            )
            
            # Create a temporary LLM-only agent for decision
            decision_messages = [{"role": "user", "content": decision_prompt}]
            try:
                decision_response = self.model.generate(decision_messages)
                decision_text = decision_response.content if hasattr(decision_response, 'content') else str(decision_response)
            except Exception as e:
                # If decision stage fails, fall back to using tools
                print(f"Warning: Decision stage failed: {e}. Proceeding with tools.")
                try:
                    return self.agent.run(query)
                except Exception as agent_error:
                    return f"Error: {str(agent_error)}"
            
            # Check if LLM explicitly requested tools
            needs_tools = "[NEED_TOOLS]" in decision_text or decision_text.strip().startswith("NEED_TOOLS")
            
            # If LLM provided a complete answer (substantial response without NEED_TOOLS), use it
            # A complete answer should be substantial and not just a question or uncertainty
            has_complete_answer = (
                len(decision_text) > 150 and  # Substantial response
                not needs_tools and  # Doesn't explicitly need tools
                not decision_text.strip().lower().startswith("i need") and
                not decision_text.strip().lower().startswith("i should") and
                not decision_text.strip().lower().startswith("i would need") and
                "?" not in decision_text[-100:]  # Doesn't end with uncertainty questions
            )
            
            if has_complete_answer:
                # LLM provided a complete answer without tools - return it
                return decision_text
            elif needs_tools:
                # LLM explicitly requested tools - proceed with agent that has tools
                try:
                    # Remove the [NEED_TOOLS] marker and proceed
                    clean_query = query
                    if "[NEED_TOOLS]" in decision_text:
                        # Extract the reason if provided
                        reason_part = decision_text.split("[NEED_TOOLS]", 1)[-1].strip()
                        if reason_part:
                            clean_query = f"{query}\n\nContext: {reason_part[:200]}"
                    
                    return self.agent.run(clean_query)
                except Exception as e:
                    # If tool usage fails, fall back to the decision response
                    error_msg = str(e)
                    if "Code parsing failed" in error_msg or "SyntaxError" in error_msg:
                        # Try with enhanced instructions
                        enhanced_query = (
                            f"{query}\n\n"
                            "CRITICAL: When generating Python code, make sure to:\n"
                            "1. Use proper string literals for all text content (e.g., use quotes: 'text' or \"text\")\n"
                            "2. Never include raw HTML tags, XML fragments, or incomplete code in your Python code\n"
                            "3. If you need to include content from search results, wrap it in quotes as a string\n"
                            "4. Ensure all code is valid Python syntax before including it in code blocks"
                        )
                        try:
                            return self.agent.run(enhanced_query)
                        except Exception as retry_error:
                            # Fall back to decision response (remove NEED_TOOLS marker)
                            fallback = decision_text.replace("[NEED_TOOLS]", "").strip()
                            return fallback if len(fallback) > 50 else (
                                f"Error: {error_msg}\n"
                                f"Initial response: {decision_text[:200]}"
                            )
                    else:
                        # For other errors, return decision response as fallback
                        fallback = decision_text.replace("[NEED_TOOLS]", "").strip()
                        return fallback if len(fallback) > 50 else (
                            f"Error: {error_msg}\n"
                            f"Initial response: {decision_text[:200]}"
                        )
            else:
                # Ambiguous case - LLM didn't clearly indicate need for tools
                # If response is substantial, use it; otherwise try with tools as fallback
                if len(decision_text) > 150 and "uncertain" not in decision_text.lower()[:100]:
                    return decision_text
                else:
                    # Try with tools as fallback
                    try:
                        return self.agent.run(query)
                    except Exception as e:
                        return decision_text if len(decision_text) > 50 else f"Error: {str(e)}"
        else:
            # Other agent modes (llm_rag, llm_web, medagent): use agent framework directly
            # The query string already contains full conversation history
            # Wrap in try-except to handle code parsing errors gracefully
            try:
                return self.agent.run(query)
            except Exception as e:
                # If code parsing fails, provide helpful error message
                error_msg = str(e)
                if "Code parsing failed" in error_msg or "SyntaxError" in error_msg:
                    # Try to run again with a clearer instruction
                    enhanced_query = (
                        f"{query}\n\n"
                        "CRITICAL: When generating Python code, make sure to:\n"
                        "1. Use proper string literals for all text content (e.g., use quotes: 'text' or \"text\")\n"
                        "2. Never include raw HTML tags, XML fragments, or incomplete code in your Python code\n"
                        "3. If you need to include content from search results, wrap it in quotes as a string\n"
                        "4. Ensure all code is valid Python syntax before including it in code blocks"
                    )
                    try:
                        return self.agent.run(enhanced_query)
                    except Exception as retry_error:
                        # If still fails, return a helpful error message
                        return (
                            f"Error: Code generation failed due to syntax issues. "
                            f"This may be caused by including raw text content (like HTML tags) in Python code. "
                            f"Please ensure all text content is properly quoted as strings.\n"
                            f"Original error: {error_msg}\n"
                            f"Retry error: {str(retry_error)}"
                        )
                else:
                    # Re-raise other errors
                    raise
    
    def build_indices(self, sample_size: int = 10000, rebuild: bool = False):
        """Build both dense and sparse retrieval indices"""
        if self.dense_tool is None:
            self.dense_tool = DenseRetrievalTool()
        if self.sparse_tool is None:
            self.sparse_tool = SparseRetrievalTool()
        
        print("Building dense retrieval index from medical textbooks...")
        self.dense_tool.build_index(sample_size=sample_size, rebuild=rebuild)
        
        print("\nBuilding sparse retrieval (BM25) index over medical textbooks...")
        self.sparse_tool.build_index(sample_size=sample_size, rebuild=rebuild)
        
        print("\nIndices built successfully!")


if __name__ == "__main__":
    # Example usage
    agent = EHRAgent()  # Uses DEFAULT_AGENT_MODEL from config
    
    # Build indices (only needed once)
    # agent.build_indices(sample_size=10000)
    
    # Run a query
    query = "Find cases of patients with chest pain and shortness of breath"
    result = agent.run(query)
    print(result)

