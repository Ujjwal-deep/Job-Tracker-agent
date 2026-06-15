import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=groq_api_key)

def classify_email(email_text:str,client:Groq):
    if not isinstance(email_text,str) or not email_text.strip():
        raise ValueError("The email text must be a non-empty string")
        
    #Valid labels for validation
    valid_labels = {
    "application_confirmation",
    "interview",
    "offer",
    "rejection"
    }

    # calling the Groq API
    chat = client.chat.completions.create(
        model = "openai/gpt-oss-20b",
        temperature = 0,
        top_p = 1,
        messages = [
            {
                "role":"system",
                "content":"""
                    You are an email classification system.

                    Classify the email into exactly one of the following categories:

                    - application_confirmation
                    - interview
                    - offer
                    - rejection

                    Return a valid JSON object matching the provided schema.

                    The confidence score should be between 0 and 1.
                """
            },
            {
                "role":"user",
                "content":email_text
            }
            ],
        response_format={"type":"json_schema",
            "json_schema":{
                "name":"email_category",
                "strict":True,
                "schema":{
                    "type":"object",
                    "properties":{
                        "category":{
                            "type":"string",
                            "enum":list(valid_labels)
                        },
                        "confidence":{
                            "type":"number"
                        }
                    },
                    "required":["category","confidence"],
                    "additionalProperties":False
                }
            }
        }
    )

    response = json.loads(chat.choices[0].message.content)
    response["category"] = response["category"].lower()
    #Guardrail to ensure the response is one of the valid labels
    if response['category'] not in valid_labels:
        raise ValueError(f"Invalid email category: {response['category']}")
    return response


print(classify_email("We have received your application and our team will carefully review it in the coming weeks. Candidates selected to move forward will be contacted directly.",client))