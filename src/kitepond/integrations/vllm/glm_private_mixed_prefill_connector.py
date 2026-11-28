# SPDX-License-Identifier: Apache-2.0
"""Private adapter for the native P allocation callbacks."""

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector as NativeMooncakeConnector,
)


class MooncakeConnector(NativeMooncakeConnector):
    _early_admission = None

    def bind_early_admission(self, owner):
        if self._early_admission is not None or self.connector_scheduler is None:
            raise ValueError("Mixed P early allocation requires its native scheduler connector")
        self._early_admission = owner

    def may_load_async(self, request):
        owner = self._early_admission
        if owner is not None and owner.waits_for_source(request):
            return True
        return super().may_load_async(request)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        owner = self._early_admission
        if owner is not None:
            match = owner.matched_tokens(request, num_computed_tokens)
            if match is not None:
                return match
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        owner = self._early_admission
        if owner is not None and owner.record_allocation(request, blocks, num_external_tokens):
            return
        return super().update_state_after_alloc(request, blocks, num_external_tokens)
