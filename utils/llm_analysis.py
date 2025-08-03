from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from utils.rag_utils import get_context

def analyze_lab_report(text):
    chunks=get_context(text)
    grounding="\n\n".join(chunks) if chunks else "No relevant context found."

    prompt=PromptTemplate.from_template("""
You are a certified medical analyst. Based on the following lab report and verified clinical guidelines below:

Lab Report:
{lab_report}

Guidelines:
{grounding}

Analyze the report and respond with a structured summary:
1. **Overview**: What type of report is this and what does it broadly assess?
2. **Normal vs Abnormal**: List all parameters that are **out of the normal range** with their values and standard reference ranges.
3. **Interpretation**: What do these abnormal values imply in layman's terms? Explain any potential underlying issues.
4. **Recommended Actions**:
   - Immediate concerns (if any)
   - Suggested next steps (e.g., further tests, specialist consultation)
   - Lifestyle/diet changes (if applicable)
5. **Final Summary for Patient**: Concise and patient-friendly summary of their health based on this report.
                                        
Make sure to use the guidelines to support your analysis and recommendations. 
Do not include any disclaimers or general medical advice not directly related to this report.
Respond in a clear, structured tabular format with headings for each section.
    """)
    chat=ChatOllama(model="llama3", temperature=0.2)
    response=chat.invoke(prompt.format(lab_report=text,grounding=grounding))
    return response.content.strip()