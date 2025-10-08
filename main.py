import os
from typing import TypedDict

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
    CallbackContext,
)
from env import TELEGRAM_BOT_TOKEN, OPENAI_API_KEY

# OPENAI API KEY 환경변수 인식하는 키값 : OPENAI_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


class AgentState(TypedDict):
    user_query: str
    messages: list


def create_workflow():
    """
    START -> analyze_query -> generate_response -> END
    :return:
    """

    # 1. LLM
    model = ChatOpenAI(model="gpt-4o-mini")

    # 2. 노드 함수들 정의 (각 노드는 State 입력받아 업데이트 된 State 반환)
    def analyze_query_node(state: AgentState) -> AgentState:
        user_query = state["user_query"]
        system_msg = SystemMessage(
            """
        당신은 전문 AI 어시스턴트입니다.
        사용자의 질문에 대해 정확하고 친절한 한국어 답변을 제공하세요.
        토큰을 최대한 절약하기 위해서 간결하게 답변하세요.
        """
        )
        return {
            "messages": [system_msg, HumanMessage(content=user_query)],
            "user_query": user_query,
        }

    def generate_response_node(state: AgentState) -> AgentState:
        message = state["messages"]
        response = model.invoke(message)

        return {
            "messages": [response],
            "user_query": state["user_query"],
        }

    # 3. 그래프 생성 및 구성
    workflow = StateGraph(AgentState)

    # 4. 노드 추가
    workflow.add_node("analyze_query_node", analyze_query_node)
    workflow.add_node("generate_response_node", generate_response_node)

    # 5. 엣지 추가
    workflow.add_edge(START, "analyze_query_node")
    workflow.add_edge("analyze_query_node", "generate_response_node")
    workflow.add_edge("generate_response_node", END)

    # 6. 그래프 컴파일
    return workflow.compile()


class CatBot:
    def __init__(self):
        self.workflow = create_workflow()

    def process_message(self, user_message: str) -> str:
        initial_state: AgentState = {
            "user_query": user_message,
            "messages": [],
        }
        result = self.workflow.invoke(initial_state)

        messages = result["messages"]

        ai_message = (
            messages[0].content
            if messages
            else "죄송합니다. 답변을 생성하는 데 문제가 발생했습니다."
        )
        return ai_message


async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:

    if update.message is None or update.message.text is None:
        return

    user_message = update.message.text

    result = CatBot().process_message(user_message)

    await update.message.reply_text(result)


app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

app.add_handler(MessageHandler(filters.TEXT, handler))

app.run_polling()
