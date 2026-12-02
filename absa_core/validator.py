import re, string


def extract_array_from_string(predicted_label):
    match = re.search(r"\[(.*\])", predicted_label)
    if match:
        return match.group(0)
    else:
        return None

def to_pred_list(text, n_elements):
    text_original = text
    text = text[text.find("[") :][1:]
    text = "[" + text
    text = text.replace("\n", "")

    text = re.sub(r"\[ *\( *[\'\"]", "", text)
    text = re.sub(r"[\"\'] *, *[\'\"]", "#####", text)
    text = re.sub(r"[\"\']\) *, *\([\"\']", "#####", text)
    text = re.sub(r"[\"\'] *\) *\]", "", text)
    matches = text.split("#####")
    matches = [match.strip() for match in matches]
    label = []
    for i in range(0, len(matches), n_elements):
        if len(matches[i : i + n_elements]) != n_elements:
            raise ValueError(f"Error in text: {text_original}")
        label.append(matches[i : i + n_elements])

    return label

def validate_label(predicted_label, input_text, unique_aspect_categories, polarities=["positive", "negative", "neutral"], task="asqp", is_string=True, allow_small_variations=False, check_unique_ac=True):
        if is_string:
          predicted_label = extract_array_from_string(predicted_label)
          if predicted_label == None:
            return [False, "no list in prediction"]
        
          try:
            label = eval(predicted_label)
          except:
            return [False, "no list in prediction"]

        else:
           label = predicted_label
        
        # 1. Check if the parsed object is a list
        try:
           if not isinstance(label, list):
              return [False, "not a list"]
        except:
           return [False, "not a list"]
        
        # 2. Check if the list contains exactly min one tuple
        if len(label) < 1:
            return [False, "no tuple found"]
        
        # 3. Check if the single element in the list is a tuple
        for element in label:
          if not isinstance(element, tuple) and task != "acd":
             return [False, "inner elements not of type tuple"]
         
        
        # ACD task:
        if task == "acd":
            # check if all elements in label are unique_aspect_categories
            for aspect in label:
                if type(aspect) != str:
                    return [False, f"aspect {aspect} not of type string"]
            return [[tuple([aspect]) for aspect in label if aspect in unique_aspect_categories]]
        
        # ACSA task:
        if task == "acsa":
            for aspect in label:
                if len(aspect) != 2:
                    return [False, "tuple has not exactly 2 elements"]
                if aspect[0] not in unique_aspect_categories:
                    return [False, f"aspect category {aspect[0]} not in unique_aspect_categories"]
                if aspect[1] not in polarities:
                    return [False, f"sentiment {aspect[1]} not in polarities"]
            return [label]
                
        
        # 4. Check if each element in the array is a tuple with exactly k elements
        n_elements_task = {"asqp": 4, "tasd": 3}
        for aspect in label:
          if len(aspect) != n_elements_task[task]:
              return [False, f"tuple has not exactly {n_elements_task[task]} elements"]
          
          for idx, item in enumerate(aspect):
            if not isinstance(item, str):
                return [False, "sentiment element not of type string"]
            
            # Check if sentiment element is empty string
            if len(item) < 1:
                return [False, "sentiment element string is empty string"]
            
            # Check if the 3rd value of the tuple is either 'positive', 'negative', or 'neutral'
            if item not in polarities and idx == 2:
                return [False, f"item {item} not a sentiment"]
            
            # Check if the category (2nd value) is in unique_aspect_categories
            if item not in unique_aspect_categories and idx == 1 and check_unique_ac == True:
                return [False, f"item {item} is not a correct aspect category"]
            
        # 5. Check if the terms are in sentence
        if allow_small_variations == True:
            new_label = []
            for tup in label:
                tup = list(tup)

                # Case 1: the aspect term differs from a phrase in the text by one character
                if tup[0] != "NULL" and tup[0].lower() not in input_text.lower():
                    if check_if_similar_phrase_exists(tup[0], input_text) == False:
                        return [False, "aspect term not in text"]
                    else:
                        tup[0] = check_if_similar_phrase_exists(tup[0], input_text)

                # Case 2: the aspect term is in the text, but with different capitalisation
                elif tup[0] != "NULL" and tup[0].lower() in input_text.lower():
                    start = input_text.lower().index(tup[0].lower())
                    end = start + len(tup[0])
                    tup[0] = input_text[start:end]

                elif tup[0] != "NULL" and tup[0].lower() not in input_text.lower():
                    return [False, "aspect term not in text"]

                # ASQP: the same checks for the opinion term
                if task == "asqp":
                    if tup[3] != "NULL" and tup[3].lower() not in input_text.lower():
                        if check_if_similar_phrase_exists(tup[3], input_text) == False:
                            return [False, "opinion term not in text"]
                        else:
                            tup[3] = check_if_similar_phrase_exists(tup[3], input_text)
                    elif tup[3] != "NULL" and tup[3].lower() in input_text.lower():
                        start = input_text.lower().index(tup[3].lower())
                        end = start + len(tup[3])
                        tup[3] = input_text[start:end]
                    elif tup[3] != "NULL" and tup[3].lower() not in input_text.lower():
                        return [False, "opinion term not in text"]

                new_label.append(tuple(tup))

            label = new_label

        else: 
           # 5. Check if terms are in sentence
           for _tuple in label:
               if not (_tuple[0] in input_text) and _tuple[0] != "NULL": 
                   return [False, "aspect term not in text"]
               if task == "asqp":
                  if not (_tuple[3] in input_text) and _tuple[3] != "NULL": 
                      return [False, "opinion term not in text"]
  
        
        label = [tuple([t.strip() for t in tup]) for tup in label]
        # 6. If all checks pass, return the array
        return [label]
    
all_chars = string.ascii_letters + string.digits + "äöüÄÖÜßàâçéèêëîïôûùüáéíóúüñàèéìíóòùáčďéěíňóřšťúůýžáéëïóöüабвгдеёжзийклмнопрстуфхцчшщыэюя" + "çğıöşü"

def check_if_similar_phrase_exists(phrase, text_gen):
    # Returns a variant of the phrase with one character replaced that occurs in the text, or False.
    for i in range(len(phrase)):
        for char in all_chars:  # Verwenden des langen Alphabets
            modified_phrase = phrase[:i] + char + phrase[i+1:]
            if modified_phrase in text_gen:
                return modified_phrase
    return False

