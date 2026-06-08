from rest_framework import serializers

class AiMessageSerializer(serializers.Serializer):
    # Define the fields you expect in the message
    role = serializers.CharField(max_length=50)
    content = serializers.CharField()

class ChatReqSerializer(serializers.Serializer):
    # Define the fields you expect in the request
    user_id = serializers.CharField(max_length=100, allow_blank=True, required=False, allow_null=True)
    message = serializers.ListField(child=AiMessageSerializer())
    session_id = serializers.CharField(max_length=100, required=False, allow_blank=True, allow_null=True)
    # Add any other fields you need
    # For example, if you expect a list of messages:
    # messages = serializers.ListField(
    #     child=serializers.CharField(max_length=1000),
    #     required=False
    # )

class AiResponseSerializer(serializers.Serializer):
    # Define the fields you expect in the response
    model = serializers.CharField(max_length=100)
    created_at = serializers.DateTimeField()
    message = AiMessageSerializer()
    done = serializers.BooleanField()
    total_duration = serializers.FloatField()
    load_duration = serializers.FloatField()



class ChatRespSerializer(serializers.Serializer):
    # Define the fields you expect in the response
    StatusDesc = serializers.CharField(max_length=100)
    Result = AiResponseSerializer()
    StatusCode = serializers.IntegerField()
    # Add any other fields you need
    # For example, if you expect a list of messages:
    # messages = serializers.ListField(
    #     child=serializers.CharField(max_length=1000),
    #     required=False
    # )

class EnhancedAiResponseSerializer(serializers.Serializer):
    ai_response = AiResponseSerializer()
    metadata = serializers.DictField(child=serializers.CharField(), required=False)

class EnhancedChatRespSerializer(serializers.Serializer):
    # Define the fields you expect in the response
    StatusDesc = serializers.CharField(max_length=100)
    Result = EnhancedAiResponseSerializer()
    StatusCode = serializers.IntegerField()
    # Add any other fields you need
    # For example, if you expect a list of messages:
    # messages = serializers.ListField(
    #     child=serializers.CharField(max_length=1000),
    #     required=False
    # )