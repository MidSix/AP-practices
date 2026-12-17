"""Transformer del Lab12 de aprendizaje profundo"""
import tensorflow as tf
import keras


class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, block_size, embedding_size, **kwargs):
        super(PositionalEmbedding, self).__init__(**kwargs)
        self.block_size = block_size
        self.embedding_size = embedding_size
        self.positional_encoding = tf.keras.layers.Embedding(block_size, embedding_size)

    def call(self, x):
        T = tf.shape(x)[1]
        pos_encoding = self.positional_encoding(tf.range(T))
        return x + pos_encoding

    def get_config(self):
        config = super().get_config()
        config.update({
            "block_size": self.block_size,
            "embedding_size": self.embedding_size,
        })
        return config


class Head(tf.keras.layers.Layer):
    """One head of self-attention"""

    def __init__(self, head_size, block_size, dropout, **kwargs):
        super(Head, self).__init__(**kwargs)
        # Capas lineales de tamanho de salida head_size
        self.key = tf.keras.layers.Dense(head_size, use_bias=False)
        self.query = tf.keras.layers.Dense(head_size, use_bias=False)
        self.value = tf.keras.layers.Dense(head_size, use_bias=False)

        # Matriz triangular inferior (causal mask). Modificar esto si queremos cambiar que tokens ve cada uno
        self.tril = tf.linalg.band_part(tf.ones((block_size, block_size)), -1, 0)

        self.dropout = tf.keras.layers.Dropout(dropout)  # se suele aplicar justo sobre la matrix previa a aplicar softmax
        self.scale_factor = tf.math.sqrt(tf.cast(head_size, tf.float32))
        self.head_size = head_size
        self.block_size = block_size
        self.dropout_rate = dropout

    def call(self, x, training=False):
        # input of size (batch, time-step, channels)
        # output of size (batch, time-step, head size)
        B, T, C = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]

        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Compute attention scores ("affinities")
        wei = tf.matmul(q, k, transpose_b=True) / self.scale_factor  # (B, T, head_size) @ (B, head_size, T) -> (B, T, T)

        # Mask out future positions
        mask = self.tril[:T, :T]  # (T, T)
        mask = tf.expand_dims(mask, axis=0)  # (1, T, T)

        # Apply the mask, setting values where mask is 0 to -inf
        wei = tf.where(mask == 0, tf.fill(tf.shape(wei), float('-inf')), wei)  # (B, T, T)

        # Apply softmax to the attention weights
        wei = tf.nn.softmax(wei, axis=-1)  # (B, T, T)

        # Apply dropout to the attention weights
        wei = self.dropout(wei, training=training)

        # Perform the weighted aggregation of the values
        out = tf.matmul(wei, v)  # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)

        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            "head_size": self.head_size,
            "block_size": self.block_size,
            "dropout": self.dropout_rate,
        })
        return config


class MultiHeadAttention(tf.keras.layers.Layer):
    """Multiple heads of self-attention in parallel"""

    def __init__(self, input_size, num_heads, block_size, dropout, n_embd=None, **kwargs):
        super(MultiHeadAttention, self).__init__(**kwargs)
        if n_embd is None:
            n_embd = input_size
        assert n_embd % num_heads == 0
        head_size = n_embd // num_heads
        self.heads = [Head(head_size, block_size, dropout) for _ in range(num_heads)]  # List of heads
        self.proj = tf.keras.layers.Dense(input_size)  # Projection layer to map back to input_size
        self.dropout = tf.keras.layers.Dropout(dropout)
        self.num_heads = num_heads
        self.head_size = head_size
        self.n_embd = n_embd
        self.input_size = input_size
        self.block_size = block_size
        self.dropout_rate = dropout

    def call(self, x, training=False):
        # Concatenate the outputs from each head along the last dimension
        head_outputs = [head(x, training=training) for head in self.heads]
        # Concatenate all the results
        out = tf.concat(head_outputs, axis=-1)  # (batch, time-step, head_size * num_heads)

        # Project the concatenated output back to the original embedding size
        out = self.proj(out)

        # Apply dropout
        out = self.dropout(out, training=training)

        return out

    def get_config(self):#Esto es para keras
        config = super().get_config()
        config.update({
            "input_size": self.input_size,
            "num_heads": self.num_heads,
            "block_size": self.block_size,
            "dropout": self.dropout_rate,
            "n_embd": self.n_embd,
        })
        return config


class FeedForward(tf.keras.layers.Layer):
    """Feed-forward network"""

    def __init__(self, input_size, dropout, **kwargs):
        super(FeedForward, self).__init__(**kwargs)
        self.linear_1 = tf.keras.layers.Dense(4 * input_size)
        self.act_1 = tf.keras.layers.ReLU()
        self.linear_2 = tf.keras.layers.Dense(input_size)
        self.dropout = tf.keras.layers.Dropout(dropout)
        self.input_size = input_size
        self.dropout_rate = dropout

    def call(self, x, training=False):
        x = self.linear_1(x)
        x = self.act_1(x)
        x = self.linear_2(x)
        x = self.dropout(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "input_size": self.input_size,
            "dropout": self.dropout_rate,
        })
        return config


class GPTBlock(tf.keras.layers.Layer):

    def __init__(self, input_size, num_heads, block_size, dropout, n_embd=None, **kwargs):
        super(GPTBlock, self).__init__(**kwargs)
        self.ln1 = tf.keras.layers.LayerNormalization()
        self.mha = MultiHeadAttention(input_size, num_heads, block_size, dropout, n_embd=n_embd)
        self.ln2 = tf.keras.layers.LayerNormalization()
        self.ffwd = FeedForward(input_size, dropout)
        self.input_size = input_size
        self.num_heads = num_heads
        self.block_size = block_size
        self.dropout_rate = dropout
        self.n_embd = n_embd

    def call(self, x, training=False):
        x = x + self.mha(self.ln1(x), training=training)
        x = x + self.ffwd(self.ln2(x), training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "input_size": self.input_size,
            "num_heads": self.num_heads,
            "block_size": self.block_size,
            "dropout": self.dropout_rate,
            "n_embd": self.n_embd,
        })
        return config


CUSTOM_OBJECTS = {
    "PositionalEmbedding": PositionalEmbedding,
    "Head": Head,
    "MultiHeadAttention": MultiHeadAttention,
    "FeedForward": FeedForward,
    "GPTBlock": GPTBlock,
}
