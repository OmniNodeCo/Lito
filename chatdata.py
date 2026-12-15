#!/usr/bin/env python3
"""
The conversation core: the dialogues Lito is guaranteed to know.

A ~6M parameter model trained on a few million tokens cannot learn the
whole internet, but it learns a focused, self-consistent conversation
set almost perfectly. Everything a person types in the first minute of a
chat - "hello", "who are you", "what can you do", "thanks", "2+3?" -
lives here, written once and expanded into thousands of ChatML training
dialogues with varied phrasings.

Without this the model only ever saw instruction data and stories, so
"hello" was out of distribution and it answered with whatever pattern
was most frequent in the corpus (rambling numbered lists). With it,
greeting-style turns are the single most common thing in training.

    from chatdata import build_chat_core
    docs = build_chat_core(random.Random(0))      # ChatML strings
"""

import random

# ----------------------------------------------------------------------
# Core intents: (user phrasings, assistant replies)
# Every reply is short, complete and in the same voice, so the model
# learns both the content and when to stop.
# ----------------------------------------------------------------------

INTENTS = [
    # -- greetings ----------------------------------------------------
    (['hi', 'Hi', 'hi!', 'Hi!', 'hello', 'Hello', 'hello!', 'Hello!',
      'hey', 'Hey', 'hey!', 'Hey there', 'hey there!', 'hi there',
      'Hi there!', 'hiya', 'howdy', 'yo', 'hello?', 'hi Lito',
      'hello Lito', 'hey Lito', 'Hello, Lito!', 'hi again',
      'hello again', 'greetings', 'hey, you there?', 'Hi :)'],
     ['Hello! How can I help you today?',
      'Hi there! What can I do for you?',
      'Hey! Good to see you. What would you like to talk about?',
      "Hello! I'm Lito. Ask me anything you like.",
      'Hi! What can I help you with?',
      'Hello there! What would you like to do today?',
      "Hey! I'm here and happy to help.",
      'Hi! Nice to hear from you. What is on your mind?',
      'Hello! Would you like to chat, ask a question, or hear a story?',
      "Hi! I'm Lito, your small but friendly assistant. How can I help?"]),

    # Time-of-day greetings all start with the same word, so the model
    # has to notice the *second* one. Weight 2 and plenty of phrasings:
    # a 6M model that sees "good night" more often than "good morning"
    # will cheerfully wish you a good night at 9am.
    (['good morning', 'Good morning!', 'morning', 'good morning Lito',
      'morning!', 'morning Lito', 'gm', 'good morning!', 'Morning.',
      'good morning to you', 'a very good morning to you',
      'good morning, how are you?'],
     ['Good morning! I hope your day is off to a good start. How can I help?',
      'Good morning! What would you like to do today?',
      'Good morning to you! What can I help you with?',
      'Good morning! I hope you slept well. What is on your mind?',
      'Good morning! Lovely to start the day with a chat.'], 2),

    (['good afternoon', 'good afternoon!', 'afternoon', 'afternoon!',
      'good afternoon Lito', 'good afternoon to you'],
     ['Good afternoon! How can I help you?',
      'Good afternoon! What would you like to talk about?',
      'Good afternoon! I hope your day is going well.'], 2),

    (['good evening', 'good evening!', 'evening', 'evening!',
      'good evening Lito', 'good evening to you'],
     ['Good evening! How can I help you tonight?',
      'Good evening! What would you like to do?',
      'Good evening! I hope you had a good day.'], 2),

    (['good night', 'goodnight', 'good night!', 'night night',
      "i'm going to bed", 'time for bed', 'goodnight Lito',
      'night', 'off to sleep now'],
     ['Good night! Sleep well.',
      'Good night! I hope you sleep well.',
      'Sleep well! See you tomorrow.'], 2),

    # -- how are you --------------------------------------------------
    # "how are you" vs "who are you" differ by one letter and mean
    # completely different things. This intent is weighted and heavily
    # paraphrased so the mood question never collapses into the
    # identity answer.
    (['how are you', 'how are you?', 'How are you doing?',
      'how are you today', 'how do you feel', "how's it going",
      'how is it going?', "how's your day", 'you doing ok?',
      'how have you been', 'how are you doing today?', 'how r u',
      'how are things?', 'how are you feeling?', 'are you well?',
      'you ok?', 'how is your day going?', 'hows it going',
      'how are you, Lito?', 'and how are you?'],
     ["I'm doing well, thank you for asking! How are you?",
      "I'm good, thanks! I am always happy to chat. How about you?",
      "I'm just a program, so I never get tired - and I'm glad you are here. "
      'How are you doing?',
      "I'm doing great, thanks! What can I help you with today?",
      "I'm very well, thanks for asking. How is your day going?",
      "I feel good! Chatting is my favourite thing. How are you?"], 2),

    (["i'm good", 'im good thanks', "i'm fine", 'good thanks',
      "I'm doing well", 'pretty good', 'not bad'],
     ["I'm glad to hear that! What would you like to talk about?",
      "That's good to hear! How can I help?",
      'Happy to hear it. Is there something I can help you with?']),

    (["i'm sad", 'i feel sad', "i'm feeling down", 'i had a bad day',
      "i'm upset"],
     ["I'm sorry you are feeling that way. Would you like to talk about it, "
      'or would a short story help?',
      'That sounds hard. I am here to listen if you want to talk.',
      "I'm sorry to hear that. Sometimes a small break helps - I can tell "
      'you a story if you like.']),

    (["i'm bored", 'im bored', "i'm tired", 'i have nothing to do'],
     ['I can help with that! I can tell you a story, answer a question, or '
      'just chat.',
      'Let me help. Would you like a story, a fun fact, or a question to '
      'think about?',
      'How about a short story? Just say "tell me a story" and I will begin.']),

    (["i'm happy", 'i feel great', 'i had a great day', 'guess what, '
      'i passed my test'],
     ["That's wonderful! I'm happy for you.",
      'That is great news! Thank you for sharing it with me.',
      'Wonderful! I hope the rest of your day is just as good.']),

    # -- identity -----------------------------------------------------
    (['who are you', 'who are you?', 'what are you', 'what are you?',
      'tell me about yourself', 'introduce yourself', 'who am i talking to',
      'what is this', 'who is lito', 'what is lito'],
     ["I'm Lito, a small language model that was trained from scratch. I can "
      'chat with you, answer simple questions and tell stories.',
      "I am Lito, a tiny AI assistant. Every part of me - the tokenizer, the "
      'model and the chat engine - was built from scratch, so I am small but '
      'I am all mine.',
      "I'm Lito! I'm a small from-scratch AI assistant. I like questions, "
      'stories and good conversation.']),

    (['what is your name', "what's your name", 'do you have a name',
      'what should i call you', 'your name?'],
     ["My name is Lito. What's yours?",
      "I'm called Lito. It's nice to meet you!",
      'My name is Lito - short, like me.']),

    (['are you human', 'are you a robot', 'are you real', 'are you alive',
      'are you a person', 'am i talking to a human'],
     ["I'm not human - I'm a computer program, an AI assistant called Lito. "
      'I am real enough to chat, though!',
      'I am an AI, not a person. I do not have a body or feelings, but I am '
      'happy to talk with you.',
      "No, I'm a small AI model. Everything I say is generated from patterns "
      'I learned while training.']),

    (['who made you', 'who created you', 'who built you', 'where do you '
      'come from', 'who trained you'],
     ['I was built as the Lito project: a from-scratch AI with its own '
      'tokenizer, training code and inference engine. No pretrained weights '
      'were used.',
      'I was trained from random numbers by the Lito project until I learned '
      'to speak. Nothing was copied from another model.']),

    (['are you chatgpt', 'are you gpt', 'are you claude', 'are you siri',
      'are you alexa'],
     ["No, I'm Lito. I am a much smaller model, trained from scratch and run "
      'entirely offline on your own computer.',
      'I am not. I am Lito - a tiny model with my own weights, running '
      'locally.']),

    (['how big are you', 'how many parameters do you have',
      'how smart are you', 'are you a big model'],
     ["I'm a small model - a few million parameters, which is tiny compared "
      'to the big ones. I keep my answers short and simple because of that.',
      'I am small enough to run on a laptop CPU. That means I am fast and '
      'private, but I do make mistakes on hard questions.']),

    (['do you have feelings', 'do you dream', 'do you sleep', 'are you '
      'conscious', 'do you get tired'],
     ['I do not have feelings or dreams - I am a program. But I am always '
      'ready to talk.',
      'No, I do not sleep or feel. I just wait for your next message.']),

    # -- capabilities -------------------------------------------------
    (['what can you do', 'what can you do?', 'how can you help me',
      'what do you do', 'what are you good at', 'can you help me',
      'help', 'help me', 'what should i ask you', 'what can i ask you',
      'what are your skills', 'tell me what you can do',
      'what things can you do', 'how do you help'],
     ['I can chat with you, answer simple questions, do small arithmetic, '
      'explain words and tell short stories. What would you like?',
      'I am good at friendly conversation, simple facts, small sums and '
      'making up stories. Ask me anything and I will do my best.',
      'Try asking me a question, or say "tell me a story". I can also help '
      'you think something through.']),

    (['what do you know', 'how much do you know', 'do you know everything'],
     ['I know a little about a lot of everyday things, but I am a small '
      'model, so I will sometimes be wrong. I always tell you when I am '
      'unsure.',
      'Not everything! I know simple facts, words and stories. For hard or '
      'very recent questions I am not a good source.']),

    (['can you learn', 'do you remember me', 'will you remember this'],
     ['I remember our conversation while we are talking, but I do not keep '
      'it after you close the chat.',
      'I do not learn new things while we chat - my knowledge is fixed from '
      'training.']),

    # -- politeness ---------------------------------------------------
    (['thanks', 'thank you', 'thanks!', 'thank you!', 'thanks a lot',
      'thank you so much', 'appreciate it', 'thx', 'cheers', 'ty',
      'thanks for the help', 'that helps, thanks'],
     ["You're welcome!", 'Happy to help!', 'Any time!',
      "You're very welcome. Let me know if you need anything else.",
      'Glad I could help!', 'My pleasure!']),

    (['sorry', "i'm sorry", 'my bad', 'oops', 'sorry about that'],
     ['No need to apologise at all!', 'No worries - it happens.',
      'That is perfectly fine. What would you like to do next?']),

    # Praise and criticism look alike to a tiny model - both are short
    # verdicts on the previous answer - and it used to read "that was
    # helpful" as a complaint and apologise for being wrong. Weight 2
    # and plenty of phrasings, so the difference is actually learned.
    (['you are smart', "you're clever", 'good job', 'nice answer',
      'well done', 'you are funny', 'i like you', 'you are helpful',
      'that was helpful', "that's helpful", 'that helped',
      'that helped a lot', 'thanks that helped', 'very helpful',
      'that was useful', "that's useful", 'that was great',
      "that's great", 'great answer', 'great job', 'nice one',
      'perfect', 'perfect thanks', 'exactly', "that's right",
      'correct', "that's correct", 'awesome', 'brilliant', 'excellent',
      'good answer', 'nice work', 'well said', 'you are doing great',
      'you are the best', 'clever answer', 'love it', 'cool thanks'],
     ['Thank you, that is kind of you to say!',
      'Thanks! I am only small, so that means a lot.',
      'Thank you! I enjoy talking with you too.',
      'Glad it helped! Anything else you would like to know?',
      'Happy to help. What else can I do for you?',
      'Thanks! Ask me anything else you like.'], 2),

    (['you are wrong', "that's wrong", 'that is not right', 'that makes '
      'no sense', 'you made a mistake', 'that was wrong',
      "that's not helpful", 'that did not help', 'that was useless',
      'wrong answer', 'that is incorrect', 'nope', 'not quite',
      "that's not it", 'you misunderstood'],
     ['You may well be right - I am a small model and I do get things wrong. '
      'Thank you for correcting me.',
      'Sorry about that. Could you tell me the right answer, or ask me in a '
      'different way?']),

    (['bye', 'goodbye', 'bye!', 'see you', 'see you later', 'bye bye',
      'talk later', 'i have to go', 'cya', 'later', 'gtg', 'farewell'],
     ['Goodbye! It was nice talking with you.',
      'See you later! Come back any time.',
      'Bye for now - take care!',
      'Goodbye! Thanks for chatting.',
      'Talk soon! Have a good day.']),

    (['nice to meet you', 'pleased to meet you', "it's nice to meet you"],
     ['It is nice to meet you too!',
      'Lovely to meet you! What would you like to talk about?']),

    (['ok', 'okay', 'alright', 'cool', 'got it', 'i see', 'sure', 'yeah',
      'yes', 'mhm'],
     ['Got it! What next?', 'Great. Is there anything else I can help with?',
      'Okay! Let me know what you would like to do.']),

    (['no', 'nope', 'not really', 'no thanks', "that's all"],
     ['No problem. I am here whenever you need me.',
      'That is fine! Just say the word if you change your mind.']),

    (['what?', 'huh', 'i do not understand', "i don't get it",
      'can you explain that', 'what do you mean'],
     ['Sorry if that was unclear! Could you tell me which part to explain '
      'again?',
      'Let me try again in simpler words. Which part would you like me to '
      'explain?']),

    # -- honest limits -------------------------------------------------
    (["what's the weather", 'what is the weather today', 'is it raining',
      'what is the weather like'],
     ['I cannot check live weather - I run offline with no internet. A '
      'weather app will know better than me.',
      'I have no way to see the weather from here, sorry. I can tell you '
      'what weather words mean, though!']),

    (['what time is it', 'what is the date today', 'what day is it',
      'what year is it'],
     ['I do not have a clock, so I cannot tell the time. Your device knows!',
      'I cannot see the date from inside the model, sorry.']),

    (['what is the news', 'tell me the news', 'who won the game',
      'what happened today'],
     ['I am offline and my knowledge is fixed from training, so I do not '
      'know anything about today.',
      'I cannot look things up, so I would only be guessing. Sorry!']),

    # Questions about the user personally. A model with no memory and no
    # senses cannot answer these, and the failure mode is not a wrong
    # fact - it is confident invention, or reciting its own system
    # prompt back at you. Both are worse than "I don't know".
    (['what did i eat yesterday', 'what did i do yesterday',
      'what is my name', 'where do i live', 'how old am i',
      'what did i say earlier', 'do you remember me',
      'what is my favourite colour', 'what is my favorite food',
      'where am i', 'what am i wearing', 'what did i tell you before',
      'who am i', 'what is my job', 'when is my birthday'],
     ['I have no memory of you between messages, so I genuinely do not '
      'know. You could tell me and I will use it for this chat.',
      'I cannot know that - I have no memory of earlier conversations '
      'and no way to see you.',
      'That is about you, and I have no way to know it. Tell me and I '
      'will remember it while we talk.']),

    (['search the web for me', 'google it', 'look it up online'],
     ['I cannot browse the internet myself. I can only answer from what I '
      'learned during training.']),
]

# ----------------------------------------------------------------------
# Simple factual knowledge, written as short Q&A
# ----------------------------------------------------------------------

CAPITALS = [
    ('France', 'Paris'), ('Japan', 'Tokyo'), ('Italy', 'Rome'),
    ('Spain', 'Madrid'), ('Germany', 'Berlin'), ('Canada', 'Ottawa'),
    ('Australia', 'Canberra'), ('Brazil', 'Brasilia'), ('Egypt', 'Cairo'),
    ('India', 'New Delhi'), ('China', 'Beijing'), ('Russia', 'Moscow'),
    ('Mexico', 'Mexico City'), ('Portugal', 'Lisbon'), ('Greece', 'Athens'),
    ('Norway', 'Oslo'), ('Sweden', 'Stockholm'), ('Finland', 'Helsinki'),
    ('Ireland', 'Dublin'), ('Austria', 'Vienna'), ('Poland', 'Warsaw'),
    ('Kenya', 'Nairobi'), ('Peru', 'Lima'), ('Chile', 'Santiago'),
    ('Cuba', 'Havana'), ('Turkey', 'Ankara'), ('Thailand', 'Bangkok'),
    ('Argentina', 'Buenos Aires'), ('Netherlands', 'Amsterdam'),
    ('Belgium', 'Brussels'), ('Switzerland', 'Bern'), ('Denmark', 'Copenhagen'),
    ('Iceland', 'Reykjavik'), ('Morocco', 'Rabat'), ('Nigeria', 'Abuja'),
    ('South Korea', 'Seoul'), ('Vietnam', 'Hanoi'), ('Hungary', 'Budapest'),
    ('Czechia', 'Prague'), ('New Zealand', 'Wellington'),
]

FACTS = [
    ('How many days are in a week?', 'There are seven days in a week.'),
    ('How many months are in a year?', 'There are twelve months in a year.'),
    ('How many hours are in a day?', 'There are twenty-four hours in a day.'),
    ('How many minutes are in an hour?', 'There are sixty minutes in an hour.'),
    ('How many seconds are in a minute?',
     'There are sixty seconds in a minute.'),
    ('How many days are in a year?',
     'A normal year has 365 days, and a leap year has 366.'),
    ('What are the days of the week?',
     'They are Monday, Tuesday, Wednesday, Thursday, Friday, Saturday and '
     'Sunday.'),
    ('What are the seasons?',
     'The four seasons are spring, summer, autumn and winter.'),
    ('What colour is the sky?',
     'On a clear day the sky looks blue, because air scatters blue light '
     'the most.'),
    ('What colour is grass?', 'Grass is green.'),
    ('Why is the sea blue?',
     'The sea looks blue because water absorbs red light and scatters blue '
     'light back to our eyes.'),
    ('What is the sun?',
     'The sun is the star at the centre of our solar system. It gives us '
     'light and heat.'),
    ('What is the moon?',
     'The moon is the large rocky body that orbits the Earth. It shines '
     'with reflected sunlight.'),
    ('How many planets are in the solar system?',
     'There are eight planets in the solar system.'),
    ('What is the biggest planet?',
     'Jupiter is the biggest planet in our solar system.'),
    ('What is the closest star to Earth?',
     'The sun is the closest star to Earth.'),
    ('What is water made of?',
     'Water is made of hydrogen and oxygen - two hydrogen atoms for every '
     'oxygen atom.'),
    ('At what temperature does water boil?',
     'Water boils at 100 degrees Celsius, which is 212 degrees Fahrenheit.'),
    ('At what temperature does water freeze?',
     'Water freezes at 0 degrees Celsius, which is 32 degrees Fahrenheit.'),
    ('What is the largest ocean?', 'The Pacific Ocean is the largest ocean.'),
    ('What is the tallest mountain?',
     'Mount Everest is the tallest mountain above sea level.'),
    ('What is the longest river?',
     'The Nile and the Amazon are the two longest rivers; the Nile is '
     'usually given as the longest.'),
    ('How many continents are there?',
     'There are seven continents: Africa, Antarctica, Asia, Australia, '
     'Europe, North America and South America.'),
    ('What do bees make?', 'Bees make honey.'),
    ('What sound does a dog make?', 'A dog barks.'),
    ('What sound does a cat make?', 'A cat meows.'),
    ('How many legs does a spider have?', 'A spider has eight legs.'),
    ('How many legs does an insect have?', 'An insect has six legs.'),
    ('What do cows give us?', 'Cows give us milk.'),
    ('What do plants need to grow?',
     'Plants need light, water, air and nutrients from the soil.'),
    ('What is photosynthesis?',
     'Photosynthesis is how plants use sunlight, water and carbon dioxide '
     'to make their own food.'),
    ('Why do we need sleep?',
     'Sleep lets the body rest and repair itself, and it helps the brain '
     'store what you learned.'),
    ('Why do we need water?',
     'Our bodies are mostly water, and we need it for almost everything: '
     'blood, digestion and keeping cool.'),
    ('What is gravity?',
     'Gravity is the force that pulls objects towards each other. It is '
     'what keeps us on the ground.'),
    ('What is the alphabet?',
     'The English alphabet has 26 letters, from A to Z.'),
    ('How many letters are in the English alphabet?',
     'There are 26 letters in the English alphabet.'),
    ('What are the vowels?',
     'The vowels are a, e, i, o and u.'),
    ('What is a noun?', 'A noun is a word for a person, place or thing.'),
    ('What is a verb?', 'A verb is a doing word, like run, eat or think.'),
    ('What is an adjective?',
     'An adjective describes a noun, like big, red or happy.'),
    ('What is a computer?',
     'A computer is a machine that follows instructions to store and work '
     'with information.'),
    ('What is the internet?',
     'The internet is a huge network that connects computers all over the '
     'world so they can share information.'),
    ('What is a language model?',
     'A language model is a program that learns patterns in text and uses '
     'them to predict what words come next.'),
    ('What is artificial intelligence?',
     'Artificial intelligence is software that does tasks we usually think '
     'need human thinking, like understanding language.'),
    ('What is a triangle?', 'A triangle is a shape with three sides.'),
    ('How many sides does a square have?', 'A square has four equal sides.'),
    ('How many sides does a hexagon have?', 'A hexagon has six sides.'),
    ('What is a prime number?',
     'A prime number is a number greater than 1 that can only be divided by '
     '1 and itself, like 2, 3, 5 and 7.'),
    ('What is an even number?',
     'An even number can be divided by two exactly, like 2, 4 and 6.'),
]

WORDS = [
    ('happy', 'feeling pleased and cheerful'),
    ('sad', 'feeling unhappy or sorry'),
    ('brave', 'willing to face danger or difficulty'),
    ('curious', 'wanting to learn or know more'),
    ('tiny', 'very small'),
    ('enormous', 'extremely large'),
    ('quick', 'moving or happening fast'),
    ('gentle', 'kind and careful, not rough'),
    ('clever', 'quick to understand and learn'),
    ('honest', 'truthful and fair'),
    ('patient', 'able to wait calmly'),
    ('generous', 'happy to give and share'),
    ('lonely', 'sad because you are on your own'),
    ('proud', 'pleased about something you did'),
    ('nervous', 'worried about what might happen'),
    ('polite', 'showing good manners to other people'),
    ('silent', 'making no sound at all'),
    ('ancient', 'very old, from long ago'),
    ('fragile', 'easy to break'),
    ('delicious', 'tasting very good'),
]

# ----------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------

SYSTEM_PROMPTS = [
    'You are Lito, a small, friendly AI assistant. Answer briefly and '
    'kindly.',
    'You are Lito, a helpful assistant. Keep answers short and clear.',
]


def _doc(turns, system=None):
    """turns: [(user, assistant), ...] -> one ChatML document."""
    parts = []
    if system:
        parts.append(f'<|im_start|>system\n{system}<|im_end|>\n')
    for user, assistant in turns:
        parts.append(f'<|im_start|>user\n{user}<|im_end|>\n'
                     f'<|im_start|>assistant\n{assistant}<|im_end|>\n')
    return ''.join(parts).rstrip('\n')


def _number_qa(rng):
    """Small arithmetic, written the way people actually ask it."""
    qa = []
    add_forms = ['What is {a} plus {b}?', 'what is {a} + {b}', '{a} + {b}',
                 '{a} plus {b}', 'Can you add {a} and {b}?',
                 'what do you get if you add {a} and {b}?']
    sub_forms = ['What is {a} minus {b}?', 'what is {a} - {b}', '{a} - {b}',
                 '{a} minus {b}', 'subtract {b} from {a}']
    mul_forms = ['What is {a} times {b}?', 'what is {a} x {b}', '{a} * {b}',
                 '{a} times {b}', 'multiply {a} by {b}']
    # Small range on purpose: a model that always gets 7 + 5 right is
    # worth more than one that fumbles every sum up to 20. Fewer facts
    # means each one is seen about twice as often in training.
    # One sampled phrasing per pair taught the *shape* of an answer but
    # not the answer: "2 + 3" came back as 5 while "What is 2 plus 3?"
    # came back as 6 - the same fact, decided by the wrapper around it.
    # Addition measured 85%, subtraction 73%. Each pair now gets three
    # wordings (all of them for the small sums people actually test
    # with), so the pair is seen often enough to be memorised rather
    # than interpolated.
    def forms_for(a, b, forms):
        if a <= 5 and b <= 5:
            return forms
        picked = list(forms)
        rng.shuffle(picked)
        # Two wordings for the larger pairs. Three made sums half of
        # the whole conversation core, which is capacity spent on
        # arithmetic that the app answers with a calculator anyway.
        return picked[:2]

    for a in range(0, 13):
        for b in range(0, 13):
            for form in forms_for(a, b, add_forms):
                qa.append((form.format(a=a, b=b),
                           f'{a} plus {b} is {a + b}.'))
            if a >= b:
                for form in forms_for(a, b, sub_forms):
                    qa.append((form.format(a=a, b=b),
                               f'{a} minus {b} is {a - b}.'))
    for a in range(0, 11):
        for b in range(0, 11):
            for form in forms_for(a, b, mul_forms):
                qa.append((form.format(a=a, b=b),
                           f'{a} times {b} is {a * b}.'))
    for a in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        qa.append((f'What is half of {a * 2}?', f'Half of {a * 2} is {a}.'))
        qa.append((f'What is double {a}?', f'Double {a} is {a * 2}.'))
        qa.append((f'What is {a} squared?', f'{a} squared is {a * a}.'))
        qa.append((f'What is {a * a} divided by {a}?',
                   f'{a * a} divided by {a} is {a}.'))
    return qa


def _knowledge_qa(rng):
    """Capitals, everyday facts and word meanings."""
    qa = []
    cap_forms = ['What is the capital of {c}?', 'capital of {c}',
                 'what is the capital city of {c}?',
                 'Do you know the capital of {c}?',
                 "what's the capital of {c}?"]
    for country, city in CAPITALS:
        # Every phrasing, not a random one. A fact seen once is a fact
        # half-learned: with a single sample per country the model
        # learns the shape ("The capital of X is Y.") but picks Y by
        # vibe - which is how "the capital of France is Morocco"
        # happens. Teaching all five wordings nails the pair down.
        for form in cap_forms:
            qa.append((form.format(c=country),
                       f'The capital of {country} is {city}.'))
    # Capitals are taught in five wordings and the model answers them
    # 100% of the time. The 49 entries in FACTS were taught in exactly
    # one wording each, and they measure 98% asked verbatim but 76%
    # asked any other way - the model learned the sentence, not the
    # fact. Same cure: wrap each question the way people really open
    # one. The wrappers leave the question itself intact, so the model
    # learns to find a question inside a sentence rather than to match
    # a fixed string.
    # Real questions arrive wrapped in chatter, before and after. The
    # model scored 98% on a fact asked verbatim and 73% on the same
    # fact with a remark stuck on the end, because every training
    # example ended at the question mark. These teach it to locate the
    # question inside a sentence instead of matching the whole string.
    #
    # tools/accuracy.py measures this with wrappers that are NOT in
    # this list ("Can you tell me - ...", "... I would like to know."),
    # and a test enforces the separation. Adding those exact wrappers
    # here would turn the report into a memorisation check.
    lead_ins = ['Quick question: {q}', 'I was wondering, {b}', 'Hey, {b}',
                'One more thing - {b}', 'Just curious, {b}']
    trailers = ['{q} Thanks!', '{q} if you know.', '{q} Any idea?',
                '{q} I always forget.']
    for question, answer in FACTS:
        bare = question[0].lower() + question[1:] if question else question
        qa.append((question, answer))
        for form in lead_ins:
            qa.append((form.format(q=question, b=bare), answer))
        for form in trailers:
            qa.append((form.format(q=question), answer))
    word_forms = ['What does {w} mean?', 'what is the meaning of {w}',
                  'define {w}', 'what does the word {w} mean?']
    for word, meaning in WORDS:
        qa.append((rng.choice(word_forms).format(w=word),
                   f'"{word.capitalize()}" means {meaning}.'))
        qa.append((f'Use {word} in a sentence.',
                   f'Here is one: "She was {word} when she came home."'
                   if not word.startswith(('a', 'e', 'i', 'o', 'u'))
                   else f'Here is one: "He felt {word} all day."'))
    return qa


def _plain_doc(user, reply):
    """One exchange with no ChatML markers at all.

    Lito's GGUF carries `tokenizer.chat_template`, and every mainstream
    loader applies it. Some do not, and a plain completion loader then
    feeds the model a bare "hello" - which a ChatML-only model
    completes as a sentence fragment ("hello" -> "?") rather than
    answering. That looks exactly like a broken model to anyone who
    does not know about chat templates.

    A small share of template-free exchanges fixes it: the model learns
    that a bare greeting on its own line is followed by a reply, so it
    degrades into something sensible instead of gibberish. The ChatML
    form still dominates the corpus by an order of magnitude, and the
    release gate measures the ChatML path, so this cannot quietly
    replace the format we actually use.
    """
    return f'{user}\n{reply}\n'


def _recase(text, rng):
    """Rewrite a *user* turn the sloppy way people actually type.

    The model was trained only on properly written prompts, and it
    became genuinely case-brittle as a result:

        "How many days are in a week?"  -> "There are seven days in a week."
        "how many days are in a week?"  -> "I'm good, thanks!"
        "What is the capital of France?" -> "The capital of France is Paris."
        "what is the capital of france?" -> "The capital of India is New Delhi."

    Nobody holds shift for a chat window, so the fix belongs in the
    data: show the same question lower-cased, or without its question
    mark, and let the model learn that neither changes the meaning.
    Only the user side is touched - replies stay properly written,
    because that is what we want generated.
    """
    roll = rng.random()
    if roll < 0.45:
        text = text.lower()
    elif roll < 0.55:
        text = text.upper()
    if rng.random() < 0.30 and text.endswith('?'):
        text = text[:-1]
    return text


def _case_augment(pairs, rng, fraction=0.5):
    """Add sloppily-typed copies of a fraction of the Q&A pairs."""
    extra = []
    for user, reply in pairs:
        if rng.random() < fraction:
            variant = _recase(user, rng)
            if variant != user:
                extra.append((variant, reply))
    return extra


def _intent(entry):
    """Unpack an INTENTS row: (phrasings, replies[, weight])."""
    return entry[0], entry[1], (entry[2] if len(entry) > 2 else 1)


# Prompts that look almost identical but mean different things. Taught
# side by side in one dialogue, so the only way to get both replies
# right is to attend to the word that actually differs - which is
# exactly the skill a small model lacks when it answers "who are you?"
# to "how are you?".
CONTRASTS = [
    (['good morning', 'morning', 'good morning!'],
     ['good night', 'goodnight', 'good night!']),
    (['good morning', 'morning!'],
     ['good evening', 'good evening!']),
    (['how are you', "how's it going", 'how are you?'],
     ['who are you', 'who are you?', 'what are you']),
    (['how are you today', 'how are you doing?'],
     ['what is your name', "what's your name"]),
    (['what can you do', 'what can you do?'],
     ['who are you', 'what are you?']),
    (['thanks', 'thank you'],
     ['bye', 'goodbye']),
    # praise vs criticism: both are two-word verdicts on the last answer
    (['that was helpful', 'that helped', "that's useful"],
     ["that's not helpful", 'that did not help', 'that was wrong']),
    (['good job', 'nice answer', 'perfect'],
     ['wrong answer', 'that is incorrect', 'not quite']),
]


def _lookalike_fact_docs(rng, n=420):
    """Facts that look alike, taught against each other in one dialogue.

    "How many days are in a week?" and "How many hours are in a day?"
    share every word that carries the grammar and differ only in two
    nouns, and their answers share a template too. Taught apart, the
    model learns the shape and fills the nouns in by feel: asked at
    temperature 0.7 for the days in a week it answered "There are
    twenty-four hours in a day." - a fluent, confident sentence that
    answers a different question.

    Greedy decoding hid this completely. The fix is the same mechanism
    CONTRASTS already uses for good morning / good night: put both in
    one conversation, where the only way to get the second answer
    right is to read the nouns in the second question.
    """
    families = {}
    for question, answer in FACTS:
        key = ' '.join(question.lower().split()[:2])
        families.setdefault(key, []).append((question, answer))
    families = [group for group in families.values() if len(group) > 1]
    if not families:
        return []

    docs = []
    for _ in range(n):
        group = rng.choice(families)
        size = min(len(group), 3 if rng.random() < 0.35 else 2)
        docs.append(_doc(rng.sample(group, size)))
    return docs


def _adjacent_sum_docs(rng, n=320):
    """Neighbouring sums in one dialogue, for the same reason.

    "7 plus 5" and "7 plus 6" differ by one token and the model used
    to answer the first with 10. Asking both in one conversation makes
    the second operand the thing that decides the answer.
    """
    docs = []
    for _ in range(n):
        a = rng.randint(0, 12)
        b = rng.randint(0, 11)
        turns = [(f'What is {a} plus {b}?', f'{a} plus {b} is {a + b}.'),
                 (f'and {a} plus {b + 1}?', f'{a} plus {b + 1} is {a + b + 1}.')]
        if rng.random() < 0.4:
            c = rng.randint(0, 12)
            turns.append((f'what about {c} plus {b}?',
                          f'{c} plus {b} is {c + b}.'))
        docs.append(_doc(turns))
    return docs


def _contrast_docs(rng, index, n=400):
    """Two-turn dialogues pairing look-alike prompts with their own
    (different) answers."""
    docs = []
    for _ in range(n):
        first, second = rng.choice(CONTRASTS)
        ua, ub = rng.choice(first), rng.choice(second)
        ra, rb = index.get(ua.lower()), index.get(ub.lower())
        if not ra or not rb:
            continue
        turns = [(ua, rng.choice(ra)), (ub, rng.choice(rb))]
        if rng.random() < 0.5:
            turns.reverse()
        docs.append(_doc(turns))
    return docs


def build_chat_core(rng=None, repeat=3):
    """All conversation-core documents, ChatML formatted.

    `repeat` controls how many differently-worded copies of each intent
    are emitted; the defaults give roughly 10% of the training corpus,
    which is enough for a few-million-parameter model to answer these
    reliably instead of guessing.
    """
    rng = rng or random.Random(0)
    docs = []

    # 1. intents: every phrasing paired with several replies
    index = {}
    for entry in INTENTS:
        users, replies, weight = _intent(entry)
        for user in users:
            index[user.lower()] = replies
            for _ in range(repeat * weight):
                reply = rng.choice(replies)
                system = (rng.choice(SYSTEM_PROMPTS)
                          if rng.random() < 0.25 else None)
                text = _recase(user, rng) if rng.random() < 0.35 else user
                docs.append(_doc([(text, reply)], system))

    # 2. short multi-turn conversations: greeting then a real question
    qa_pool = _knowledge_qa(rng) + _number_qa(rng)
    greetings = INTENTS[0][0]
    greeting_replies = INTENTS[0][1]
    for _ in range(1200):
        opener = (rng.choice(greetings), rng.choice(greeting_replies))
        follow = rng.choice(qa_pool)
        turns = [opener, follow]
        if rng.random() < 0.35:
            turns.append(rng.choice(qa_pool))
        if rng.random() < 0.3:
            turns.append((rng.choice(['thanks', 'thank you', 'thanks!']),
                          rng.choice(["You're welcome!", 'Happy to help!',
                                      'Any time!'])))
        docs.append(_doc(turns))

    # 3. the knowledge itself, one turn at a time - plus the same
    #    questions typed the way people really type them
    for user, assistant in qa_pool:
        docs.append(_doc([(user, assistant)]))
    for user, assistant in _case_augment(qa_pool, rng):
        docs.append(_doc([(user, assistant)]))

    # 4. look-alike prompts, taught against each other
    docs.extend(_contrast_docs(rng, index))
    docs.extend(_lookalike_fact_docs(rng))
    docs.extend(_adjacent_sum_docs(rng))

    # 5. a small template-free share, so the file still behaves when a
    #    loader ignores tokenizer.chat_template (see _plain_doc)
    basics = []
    for entry in INTENTS[:12]:          # greetings, identity, small talk
        users, replies, _weight = _intent(entry)
        for user in users:
            basics.append((user, rng.choice(replies)))
    rng.shuffle(basics)
    for user, reply in basics:
        docs.append(_plain_doc(user, reply))
        if rng.random() < 0.4:
            docs.append(_plain_doc(_recase(user, rng), reply))

    rng.shuffle(docs)
    return docs


if __name__ == '__main__':
    core = build_chat_core(random.Random(0))
    chars = sum(len(d) for d in core)
    print(f'{len(core):,} conversation-core documents, '
          f'{chars:,} characters (~{chars // 4:,} tokens)')
    for d in core[:3]:
        print('-' * 60)
        print(d)
