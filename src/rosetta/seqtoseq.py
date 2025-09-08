import numpy as np
import keras 

class seq2seq :
    def __init__(self,num_encoder_tokens,num_decoder_tokens,latent_dim,encoder_type,decoder_type,optimizer,loss) :
        self.encoder_type = encoder_type
        self.decoder_type = decoder_type
        self.num_encoder_tokens = num_encoder_tokens
        self.num_decoder_tokens = num_decoder_tokens
        self.latent_dim = latent_dim
        self.optimizer=optimizer
        self.loss=loss
        self.build_model()
    
    def build_rnn_layer(self, rnn_type, return_sequences=False, return_state=True):
        """Renvoie la couche RNN correspondante"""
        if rnn_type == 'LSTM':
            return keras.layers.LSTM(self.latent_dim, return_sequences=return_sequences, return_state=return_state)
        elif rnn_type == 'GRU':
            return keras.layers.GRU(self.latent_dim, return_sequences=return_sequences, return_state=return_state)
        elif rnn_type == 'SimpleRNN':
            return keras.layers.SimpleRNN(self.latent_dim, return_sequences=return_sequences, return_state=return_state)
        else:
            raise ValueError("encoder_type/decoder_type doit être 'LSTM', 'GRU' ou 'SimpleRNN'")
    
    def build_model(self):
        # --- Encodeur ---
        encoder_inputs = keras.layers.Input(shape=(None, self.num_encoder_tokens))
        encoder_rnn = self.build_rnn_layer(self.encoder_type, self.latent_dim)
        encoder_outputs = encoder_rnn(encoder_inputs)
        
        if self.encoder_type == 'LSTM':
            # LSTM retourne (output, h, c)
            encoder_states = encoder_outputs[1:]
        else:
            # GRU / SimpleRNN retourne (output, h)
            encoder_states = [encoder_outputs[1]]
        
                # --- Décodeur ---
        decoder_inputs = keras.layers.Input(shape=(None, self.num_decoder_tokens))
        decoder_rnn = self.build_rnn_layer(self.decoder_type, self.latent_dim, True)
        decoder_outputs, *_ = decoder_rnn(decoder_inputs, initial_state=encoder_states)
        decoder_dense = keras.layers.Dense(self.num_decoder_tokens, activation='softmax')
        decoder_outputs = decoder_dense(decoder_outputs)
        
        # --- Modèle complet ---
        self.model = keras.models.Model([encoder_inputs, decoder_inputs], decoder_outputs)
        self.model.compile(optimizer=self.optimizer, loss=self.loss)
    
    def summary(self):
        self.model.summary()
    
    def fit(self, encoder_input_data, decoder_input_data, decoder_target_data, batch_size, epochs) :
        self.model.fit([encoder_input_data, decoder_input_data], decoder_target_data,batch_size=batch_size,epochs=epochs)
    
    def predict(self, encoder_input_data, decoder_input_data):
        return self.model.predict([encoder_input_data, decoder_input_data])