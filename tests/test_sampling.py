"""Sampling overrides preserve defaults and map to native provider fields."""

from __future__ import annotations

import unittest
from unittest import mock

from wrencode import backends
from wrencode.sampling import Sampling


class TestSampling(unittest.TestCase):
    def test_invalid_values(self):
        for temperature in (-0.1, 2.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                Sampling(temperature=temperature)
        for tokens in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                Sampling(max_tokens=tokens)

    def test_openai_request_override_and_following_default(self):
        with (
            mock.patch.object(backends, "BACKEND", "openai"),
            mock.patch.object(backends, "_openai_request", return_value={}) as request,
        ):
            backends.get_response([], "system", None, sampling=Sampling(0, 27))
            first = request.call_args.args[0]
            self.assertEqual((first["temperature"], first["max_tokens"]), (0, 27))
            backends.get_response([], "system", None)
            default = request.call_args.args[0]
            self.assertEqual(
                (default["temperature"], default["max_tokens"]),
                (0.3, backends.MAX_TOKENS),
            )

    def test_anthropic_default_omits_temperature_and_override_is_explicit(self):
        with (
            mock.patch.object(backends, "BACKEND", "anthropic"),
            mock.patch.object(backends, "_http_post", return_value={}) as request,
        ):
            backends.get_response([], "system", None)
            self.assertNotIn("temperature", request.call_args.args[1])
            backends.get_response([], "system", None, sampling=Sampling(0.7, 42))
            self.assertEqual(request.call_args.args[1]["temperature"], 0.7)
            self.assertEqual(request.call_args.args[1]["max_tokens"], 42)
            with self.assertRaises(ValueError):
                backends.get_response([], "system", None, sampling=Sampling(1.5))

    def test_bedrock_native_fields(self):
        with (
            mock.patch.object(backends, "BACKEND", "bedrock"),
            mock.patch.object(
                backends, "_bedrock_converse_call", return_value={}
            ) as request,
        ):
            backends.get_response([], "system", None, sampling=Sampling(0.6, 40))
            self.assertEqual(
                request.call_args.args[0]["inferenceConfig"],
                {"maxTokens": 40, "temperature": 0.6},
            )

    def test_local_weights_receive_sampling(self):
        state = (object(), object())
        with (
            mock.patch.object(backends, "BACKEND", "mlx"),
            mock.patch.object(
                backends, "_generate_local", return_value="ok"
            ) as generate,
        ):
            backends.get_response([], "system", state, sampling=Sampling(0, 10))
            self.assertEqual(generate.call_args.args[1:], (state, 10, 0))

    def test_tinker_preserves_temperature_and_renames_token_budget(self):
        with (
            mock.patch.object(backends, "BACKEND", "tinker"),
            mock.patch.object(backends, "_http_post", return_value={}) as request,
        ):
            backends.get_response([], "system", None, sampling=Sampling(0.2, 22))
            body = request.call_args.args[1]
            self.assertEqual(body["temperature"], 0.2)
            self.assertEqual(body["max_completion_tokens"], 22)
            self.assertNotIn("max_tokens", body)
