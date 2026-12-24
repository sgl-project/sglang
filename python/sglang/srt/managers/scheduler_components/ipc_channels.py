from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import zmq

from sglang.srt.managers.scheduler_components.output_sender import (
    CallbackSender,
    SchedulerOutputCallback,
    SenderWrapper,
)
from sglang.srt.server_args import PortArgs
from sglang.srt.utils.network import get_zmq_socket

if TYPE_CHECKING:
    from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
        ScriptedTokenizerRecvProxy,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SchedulerIpcChannels:
    recv_from_tokenizer: Union[zmq.Socket, "ScriptedTokenizerRecvProxy"]
    send_to_tokenizer: Union[SenderWrapper, CallbackSender]
    send_to_detokenizer: Union[SenderWrapper, CallbackSender]
    send_metrics_from_scheduler: Optional[zmq.Socket]
    # Raw sockets and their original endpoints for disconnecting after restore.
    connected_sockets: tuple[tuple[zmq.Socket, str], ...] = ()

    @classmethod
    def create(
        cls,
        *,
        port_args: PortArgs,
        is_rank_zero: bool,
        skip_tokenizer_init: bool,
        metrics_enabled: bool,
        enable_scripted_runtime: bool,
        output_sink: Optional[SchedulerOutputCallback] = None,
    ) -> "SchedulerIpcChannels":
        context = zmq.Context(2)
        connected = []

        def connect(socket_type: zmq.SocketType, endpoint: str) -> zmq.Socket:
            sock = get_zmq_socket(context, socket_type, endpoint, bind=False)
            # Source IP pinning can change the endpoint passed to libzmq.
            connected.append((sock, sock.getsockopt_string(zmq.LAST_ENDPOINT)))
            return sock

        if is_rank_zero:
            recv_from_tokenizer = connect(zmq.PULL, port_args.scheduler_input_ipc_name)
            if enable_scripted_runtime:
                from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
                    ScriptedTokenizerRecvProxy,
                )

                recv_from_tokenizer = ScriptedTokenizerRecvProxy(
                    underlying=recv_from_tokenizer
                )

            send_to_tokenizer = SenderWrapper(
                connect(zmq.PUSH, port_args.tokenizer_ipc_name)
            )
            # Without decode work, send outputs straight to the tokenizer side.
            output_endpoint = (
                port_args.tokenizer_ipc_name
                if skip_tokenizer_init
                else port_args.detokenizer_ipc_name
            )
            send_to_detokenizer = SenderWrapper(connect(zmq.PUSH, output_endpoint))
        else:
            recv_from_tokenizer = None
            send_to_tokenizer = SenderWrapper(None)
            send_to_detokenizer = SenderWrapper(None)

        if output_sink is not None:
            # An in-process consumer takes this rank's outputs instead of the
            # tokenizer and detokenizer processes.
            send_to_tokenizer = send_to_detokenizer = CallbackSender(output_sink)

        if metrics_enabled:
            send_metrics_from_scheduler = connect(zmq.PUSH, port_args.metrics_ipc_name)
        else:
            send_metrics_from_scheduler = None

        return cls(
            recv_from_tokenizer=recv_from_tokenizer,
            send_to_tokenizer=send_to_tokenizer,
            send_to_detokenizer=send_to_detokenizer,
            send_metrics_from_scheduler=send_metrics_from_scheduler,
            connected_sockets=tuple(connected),
        )
