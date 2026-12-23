import uuid
from datetime import timedelta, date

from model_embed import EmbedVectors


class ClientBase:
    def __init__(self, client):
        