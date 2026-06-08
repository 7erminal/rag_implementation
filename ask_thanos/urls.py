"""
URL configuration for ai_chat_backend project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.urls import path, include
from rest_framework import routers
from ask_thanos.thanos_views import t_views

router = routers.DefaultRouter()
router.register(r'chat', t_views.OptimizedChatReqView, basename='chat')

urlpatterns = [
    # path('api/', include('ai_chat.urls'))
    path('v1/', include(router.urls)),
]
