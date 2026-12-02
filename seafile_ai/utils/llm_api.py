import json
import logging
import re

import litellm

from seafile_ai.config import LLM_MODEL_ID_MODELS_MAP, LLM_MODEL_TIER_MODELS_MAP, DEFAULT_LLM_MODEL
from seafile_ai.utils import LLMChatCompletionException
from seafile_ai.utils.constants import MODEL_USAGE_STATISTIC_CHANNEL_NAME

logger = logging.getLogger(__name__)


def get_llm_client_by_model_id(data_logger, model_id):
    model_config = LLM_MODEL_ID_MODELS_MAP.get(model_id, DEFAULT_LLM_MODEL) if model_id else DEFAULT_LLM_MODEL
    return LLMAPI(data_logger, model_config.get('model'), model_config.get('type', 'openai'), model_config.get('url'), model_config.get('key'))


def get_llm_client_by_model_tier(data_logger, tier):
    model_config = LLM_MODEL_TIER_MODELS_MAP.get(tier, DEFAULT_LLM_MODEL)
    return LLMAPI(data_logger, model_config.get('model'), model_config.get('type', 'openai'), model_config.get('url'), model_config.get('key'))


class LLMAPI:
    def __init__(self, data_logger, model, llm_type='openai', base_url=None, api_key=None, timeout=180):
        self.data_logger = data_logger
        self.timeout = timeout
        self.last_token_usage = {}
        if llm_type == 'other':
            llm_type = 'hosted_vllm'
        if llm_type in ('other', 'hosted_vllm') and not base_url:
            raise ValueError(f'The llm_url has to set in llm_type = {llm_type}')
        self.llm_type = llm_type
        self.model = f'{llm_type}/{model}' if llm_type else model
        self.model_id = model
        self.base_url = base_url
        self.api_key = api_key

    def completion(self, **kwargs):
        if 'model' in kwargs:
            kwargs.pop('model')
        if 'base_url' in kwargs:
            kwargs.pop('base_url')
        if 'api_key' in kwargs:
            kwargs.pop('api_key')

        context = kwargs.pop('context', {})
        request_timeout = kwargs.pop('request_timeout_seconds', None)
        timeout = self.timeout
        if isinstance(request_timeout, (int, float)) and 0 < request_timeout <= self.timeout:
            timeout = request_timeout
        try:
            gpt_version = re.search(r'\bgpt-(\d+)\b', self.model_id)
            if gpt_version and int(gpt_version.group(1)) >= 5:
                kwargs['temperature'] = 1
                if kwargs.get('tools'):
                    kwargs.setdefault('reasoning_effort', 'low')
            if re.search(r'\bclaude\b', self.model_id, re.IGNORECASE):
                # Newer Claude models reject temperature, including explicit values.
                kwargs.pop('temperature', None)
            gemini_version = re.search(r'\bgemini-(\d+)\b', self.model_id, re.IGNORECASE)
            if gemini_version and int(gemini_version.group(1)) >= 3:
                # Gemini 3+ gateways may reject temperature; use the model default.
                kwargs.pop('temperature', None)
            if self.llm_type == 'openai' and 'reasoning_effort' in kwargs:
                allowed_params = list(kwargs.get('allowed_openai_params') or [])
                if 'reasoning_effort' not in allowed_params:
                    allowed_params.append('reasoning_effort')
                kwargs['allowed_openai_params'] = allowed_params
            response = litellm.completion(
                model=self.model,
                base_url=self.base_url,
                api_key=self.api_key,
                custom_llm_provider=self.llm_type,
                timeout=timeout,
                **kwargs,
            )
        except Exception as error:
            logger.error('Chat completion error: %s', str(error))
            raise LLMChatCompletionException('LLM chat completion error: %s' % error)

        try:
            self.last_token_usage = {
                'input_tokens': response.usage.prompt_tokens,
                'output_tokens': response.usage.completion_tokens,
            }
        except Exception:
            self.last_token_usage = {}
        self._logger_usage_from_response(response, context)
        return response

    def _run_completion(self, messages, context=None, **kwargs):
        context = context or {}
        assert isinstance(messages, (list, tuple))

        kwargs['messages'] = messages
        request_timeout = context.get('request_timeout_seconds')
        if isinstance(request_timeout, (int, float)):
            kwargs['request_timeout_seconds'] = request_timeout
        if 'temperature' not in kwargs:
            kwargs['temperature'] = 0
        if kwargs.get('json_mode'):
            kwargs.pop('json_mode')
            response_format = kwargs.get('response_format', {})
            response_format.update({'type': 'json_object'})
            kwargs['response_format'] = response_format

        return self.completion(context=context, **kwargs)

    def run(self, messages, context=None, **kwargs):
        response = self._run_completion(messages, context, **kwargs)
        return response.choices[0].message.to_dict() if 'tools' in kwargs else response.choices[0].message.content

    def run_with_metadata(self, messages, context=None, **kwargs):
        """Return text together with completion metadata needed by callers.

        Most existing features only need the generated text and continue to
        use ``run``. Long-running structured tasks also need the provider's
        finish reason so they can distinguish a complete response from JSON
        that was cut off by an output limit.
        """
        response = self._run_completion(messages, context, **kwargs)
        choice = response.choices[0]
        finish_reason = getattr(choice, 'finish_reason', None)
        return {
            'content': choice.message.content,
            'finish_reason': finish_reason if isinstance(finish_reason, str) else None,
            'token_usage': dict(self.last_token_usage),
        }

    def logger_usage(self, token_usage, context, model=None):
        if context.get('log_data') is False:
            return
        try:
            self.data_logger.log_data(MODEL_USAGE_STATISTIC_CHANNEL_NAME, json.dumps({
                'model': self.model_id if not model else model,
                'usage': {
                    'prompt_tokens': token_usage.get('input_tokens', 0),
                    'completion_tokens': token_usage.get('output_tokens', 0),
                    'total_tokens': token_usage.get('total_tokens', 0),
                },
                'repo_id': context.get('repo_id'),
                'scenario': context.get('scenario', 'unknown'),
            }))
        except Exception as error:
            logger.warning('Chat completed but failure to log usages: %s', error)

    def _logger_usage_from_response(self, response, context, model=None):
        try:
            self.logger_usage({
                'input_tokens': response.usage.prompt_tokens,
                'output_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens,
            }, context, model)
        except Exception:
            pass
