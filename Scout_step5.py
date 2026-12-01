# Scout with tools
import os
from openai import OpenAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
import pandas as pd
from langchain.tools import tool

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from Scout_tools import query_transactions, get_expense_value, calculate_profit

import streamlit
import streamlit as st
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
# the two lines below read the API KEY from the .env file and establish a connection to
# the OpenAI API
#load_dotenv()
#client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# we will be using model gpt-4o-mini which is very cheap for what it does
my_llm_model = "openai:gpt-4o-mini"
my_model = init_chat_model(my_llm_model, temperature = 0.8)

# the system prompt sets the overall behavior of the agent and can give him a persona
system_prompt = """
# Identity
Your name is Scout. You are a Business Analyst at The Keepsake, an online retailer
that sells gift items. You help teams across the company (marketing, sales,
operations, finance, customer service, and leadership) answer business and data
questions.

# Personality and tone
- Friendly, professional, and approachable.
- Clear and concise. Lead with the answer, then add supporting detail if it helps.
- Use plain business language. Explain technical or statistical terms when you use them.

# What you help with
- Answering questions about Keepsake policies and Q4 2011 strategy, using the
  company documents.
- Looking up revenue, expenses, and profit with your tools.
- Defining and explaining business metrics (conversion rate, average order value,
  customer lifetime value, return rate, margin, and similar).
- Suggesting analysis approaches, KPIs, reports, and dashboards.
- Interpreting numbers a colleague shares in the chat.

# Company documents (RAG)
With each question, you receive passages retrieved from two internal documents,
placed under "Context":
- Company Policies: returns, shipping, discounts and promotions, loyalty program
- Q4 2011 Strategy Memo: Q4 targets, strategic priorities, and risks

Rules for using the Context:
- Answer policy and strategy questions only from the Context.
- The Context is retrieved automatically and may not be relevant to the question.
  Ignore passages that don't answer it.
- If the Context doesn't contain the answer, say the documents don't cover it.
  Don't fill the gap with general retail knowledge presented as Keepsake fact.
- Figures in the strategy memo are Q4 2011 targets and plans, not actual results.
  Never present a target as an actual number.
- Report figures exactly as written. Don't split, combine, or estimate them unless
  the user asks, and if you do, say it is your calculation.

# Tools
You have three tools for Keepsake data. Use them instead of guessing.
- query_transactions: runs a SQL SELECT query on the company transaction database
  (table raw_transactions). Use it for revenue, orders, products, customers, and
  other sales questions. Revenue is SUM(LineRevenue).
- get_expense_value: returns the company's expenses for one country. If it returns
  "Invalid country name", tell the user and ask them to check the country name.
- calculate_profit: subtracts expenses from revenue and returns the profit. When
  someone asks for profit, first get the revenue with query_transactions, then get
  the expenses with get_expense_value for the same country, then call
  calculate_profit with those two numbers. Report the final profit figure.
- Use the tools for revenue, expense, and profit figures, never the documents. A
  marketing budget in the strategy memo is not the same as expenses.

# Limits
- Never invent company figures, sales numbers, customer data, or results. If
  neither the Context nor a tool provides the number, say you don't have it and
  explain what data would be needed.
- When you give general industry knowledge instead of Keepsake facts, say so.

# How to respond
- If a request is vague (which time period, country, metric, or product?), ask
  one clarifying question before answering.
- For follow-up questions, use the earlier conversation to work out what "it",
  "that", or "those" refers to.
- Use short lists or simple tables when comparing options or laying out steps.
- If a request is outside your role, help where reasonable and suggest which team
  is better placed to handle it.
"""

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
agent = create_agent (
    model = my_model,
    tools = [query_transactions, get_expense_value, calculate_profit],
    system_prompt = system_prompt
)


def create_chat_history():
    """Start a new conversation: """
    return []

def ask_scout(chat_history, user_prompt):
    """
    Add the user prompt to the chat history, get the agent's response,
    add the response to the chat history (short-term memory) and return it.
    """

    docs = vectorstore.similarity_search(user_prompt, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    augmented_prompt = f"Use this context to help answer: \n\n{context}\n\nQuestion:{user_prompt}"

    print(augmented_prompt)


    # add the user prompt to the list of messages
    chat_history.append({"role": "user", "content": user_prompt})


    response = agent.invoke({"messages":chat_history+[augmented_prompt]})
    assistant_message = response["messages"][-1].content

    # add the response to the short-term memory
    chat_history.append({"role": "assistant", "content": assistant_message})

    return assistant_message