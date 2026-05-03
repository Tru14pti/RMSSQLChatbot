import json
import logging
from typing import List

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from pymongo import MongoClient, errors

logger = logging.getLogger(__name__)


class MongoDBChatMessageHistory(BaseChatMessageHistory):
    def __init__(
        self,
        connection_string: str,
        session_id: str,
        context_limit: int,
        database_name: str = "chat_history",
        collection_name: str = "message_store",
    ):
        self.session_id    = session_id
        self.context_limit = context_limit

        try:
            self.client = MongoClient(connection_string)
        except errors.ConnectionFailure as e:
            logger.error("MongoDB connection failed: %s", e)
            raise

        self.collection = self.client[database_name][collection_name]
        self.collection.create_index("SessionId")

        last = self.collection.find(
            {"SessionId": self.session_id}
        ).sort("id", -1).limit(1)
        self._next_id = (next(iter(last), {}).get("id", 0)) + 1

    @property
    def messages(self) -> List[BaseMessage]:
        try:
            cursor = self.collection.find(
                {"SessionId": self.session_id}
            ).sort("id", -1).limit(self.context_limit)
            return messages_from_dict(
                [json.loads(doc["History"]) for doc in cursor]
            )
        except errors.OperationFailure as e:
            logger.error("Failed to retrieve messages: %s", e)
            return []

    def add_message(self, message: BaseMessage) -> None:
        try:
            self.collection.insert_one({
                "SessionId": self.session_id,
                "id":        self._next_id,
                "History":   json.dumps(message_to_dict(message)),
            })
            self._next_id += 1
        except errors.WriteError as e:
            logger.error("Failed to write message: %s", e)

    def clear(self) -> None:
        try:
            self.collection.delete_many({"SessionId": self.session_id})
            self._next_id = 1
        except errors.WriteError as e:
            logger.error("Failed to clear session: %s", e)