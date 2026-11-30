"""
Tests for [EIP-8360: TCREATE Opcode](https://eips.ethereum.org/EIPS/eip-8360).

Covers EIP-8360 / ethereum/EIPs#12721 semantics:
- 0xfe address prefix, no deployer nonce bump, end-of-tx code/nonce discard
- SLOAD/SSTORE halt in a TCREATE account context
- CREATE2 permitted inside TCREATE (persists, bumps nonce, collides cross-tx)
- CREATE collision inside TCREATE incrementing nonce for subsequent CREATE
- Balance state-gas table (0 -> x -> 0 refill via CALL and SENDALL, self-CALL
  and self-SENDALL zero-adjustment, SENDALL into 0-balance TCREATE beneficiary,
  CALL(gas=0, value=1) caller-frame charging, Type-6 FrameTransaction refill)
- Full EXTCODEHASH / EXTCODESIZE 3-phase lifecycle (initcode, runtime, post-tx)
"""

import pytest
from execution_testing import (
    Account,
    Address,
    Alloc,
    Block,
    BlockchainTestFiller,
    Bytecode,
    Conditional,
    Frame,
    Initcode,
    Op,
    StateTestFiller,
    Storage,
    Transaction,
    compute_create2_address,
    compute_create_address,
    compute_tcreate_address,
)
from execution_testing import Macros as Om

from ..eip8141_frame_transactions.spec import Spec as Spec8141
from .spec import ref_spec_8360

REFERENCE_SPEC_GIT_PATH = ref_spec_8360.git_path
REFERENCE_SPEC_VERSION = ref_spec_8360.version

pytestmark = pytest.mark.valid_from("EIP8360")

SALT = 0x8360
APPROVE_ALL = Op.APPROVE(0, 0, Spec8141.APPROVE_EXECUTION_AND_PAYMENT)
EMPTY_CODE_HASH = Bytecode().keccak256()


def _factory_tcreate(initcode: Bytecode, value: int = 0) -> Bytecode:
    """Factory code: TCREATE then store the returned address in slot 0."""
    return Om.MSTORE(initcode, 0) + Op.SSTORE(
        0,
        Op.TCREATE(value=value, offset=0, size=len(initcode), salt=SALT),
    )


@pytest.mark.parametrize("endowment", [0, 3])
def test_tcreate_end_of_tx_clears_code_keeps_balance(
    state_test: StateTestFiller,
    pre: Alloc,
    endowment: int,
) -> None:
    """
    After TCREATE, the account has no code or nonce in the post-state;
    a non-zero endowment remains as balance.
    """
    runtime = Op.STOP
    initcode = Initcode(deploy_code=runtime)
    factory = pre.deploy_contract(
        code=_factory_tcreate(initcode, value=endowment),
        balance=endowment + 1,
    )
    tcreated = compute_tcreate_address(factory, SALT, initcode)

    storage = Storage()
    entry = pre.deploy_contract(
        code=Op.SSTORE(storage.store_next(1), Op.CALL(address=factory)),
        storage=storage.canary(),
    )
    sender = pre.fund_eoa()

    post: dict[Address, Account] = {
        entry: Account(storage=storage),
        factory: Account(
            storage={0: tcreated},
            balance=1,
            nonce=1,
        ),
    }
    if endowment:
        post[tcreated] = Account(balance=endowment, nonce=0, code=b"")
    else:
        post[tcreated] = Account.NONEXISTENT

    state_test(
        pre=pre,
        tx=Transaction(sender=sender, to=entry, gas_limit=1_000_000),
        post=post,
    )


def test_tcreate_address_differs_from_create2(
    state_test: StateTestFiller,
    pre: Alloc,
) -> None:
    """0xfe prefix separates TCREATE addresses from CREATE2."""
    initcode = Initcode(deploy_code=Op.STOP)
    factory = pre.deploy_contract(
        code=_factory_tcreate(initcode),
        balance=1,
    )
    tcreate_addr = compute_tcreate_address(factory, SALT, initcode)
    create2_addr = compute_create2_address(factory, SALT, initcode)
    assert tcreate_addr != create2_addr

    storage = Storage()
    entry = pre.deploy_contract(
        code=Op.SSTORE(storage.store_next(1), Op.CALL(address=factory)),
        storage=storage.canary(),
    )
    sender = pre.fund_eoa()

    state_test(
        pre=pre,
        tx=Transaction(sender=sender, to=entry, gas_limit=1_000_000),
        post={
            entry: Account(storage=storage),
            factory: Account(storage={0: tcreate_addr}, nonce=1),
            tcreate_addr: Account.NONEXISTENT,
            create2_addr: Account.NONEXISTENT,
        },
    )


def test_tcreate_does_not_increment_deployer_nonce(
    state_test: StateTestFiller,
    pre: Alloc,
) -> None:
    """TCREATE leaves the executing account's nonce unchanged."""
    initcode = Initcode(deploy_code=Op.STOP)
    factory = pre.deploy_contract(
        code=_factory_tcreate(initcode),
        balance=1,
    )
    tcreated = compute_tcreate_address(factory, SALT, initcode)

    storage = Storage()
    entry = pre.deploy_contract(
        code=Op.SSTORE(storage.store_next(1), Op.CALL(address=factory)),
        storage=storage.canary(),
    )
    sender = pre.fund_eoa()

    state_test(
        pre=pre,
        tx=Transaction(sender=sender, to=entry, gas_limit=1_000_000),
        post={
            entry: Account(storage=storage),
            factory: Account(storage={0: tcreated}, nonce=1),
            tcreated: Account.NONEXISTENT,
        },
    )


def test_sstore_halts_in_tcreate_context(
    state_test: StateTestFiller,
    pre: Alloc,
) -> None:
    """SSTORE in a TCREATE account exceptional-halts the create frame."""
    initcode = Initcode(deploy_code=Op.STOP, initcode_prefix=Op.SSTORE(0, 1))
    factory = pre.deploy_contract(
        code=_factory_tcreate(initcode),
        balance=1,
    )
    tcreated = compute_tcreate_address(factory, SALT, initcode)
    sender = pre.fund_eoa()

    state_test(
        pre=pre,
        tx=Transaction(sender=sender, to=factory, gas_limit=3_000_000),
        post={
            factory: Account(storage={0: 0}, nonce=1),
            tcreated: Account.NONEXISTENT,
        },
    )


def test_create_from_tcreate_persists(
    state_test: StateTestFiller,
    pre: Alloc,
) -> None:
    """CREATE from a TCREATE account deploys a persistent child."""
    child_runtime = Op.SSTORE(0, 0xC0DE) + Op.STOP
    child_init = Initcode(deploy_code=child_runtime)
    runtime = (
        Om.MSTORE(child_init, 0)
        + Op.CREATE(value=0, offset=0, size=len(child_init))
        + Op.STOP
    )
    initcode = Initcode(deploy_code=runtime)
    factory = pre.deploy_contract(
        code=(
            Om.MSTORE(initcode, 0)
            + Op.SSTORE(
                0,
                Op.TCREATE(value=0, offset=0, size=len(initcode), salt=SALT),
            )
            + Op.SSTORE(1, Op.CALL(address=Op.SLOAD(0)))
        ),
        balance=1,
    )
    tcreated = compute_tcreate_address(factory, SALT, initcode)
    child = compute_create_address(address=tcreated, nonce=1, opcode=Op.CREATE)

    storage = Storage()
    entry = pre.deploy_contract(
        code=Op.SSTORE(storage.store_next(1), Op.CALL(address=factory)),
        storage=storage.canary(),
    )
    sender = pre.fund_eoa()

    state_test(
        pre=pre,
        tx=Transaction(sender=sender, to=entry, gas_limit=3_000_000),
        post={
            entry: Account(storage=storage),
            factory: Account(storage={0: tcreated, 1: 1}, nonce=1),
            tcreated: Account.NONEXISTENT,
            child: Account(nonce=1, code=child_runtime),
        },
    )


def test_create2_inside_tcreate_persists_bumps_nonce_and_collides_cross_tx(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
) -> None:
    """
    EIPs#12721 permits CREATE2 inside a TCREATE account:
    - Tx 1: TCREATE runs CREATE2 (persistent child) then CREATE (derives
      nonce-2 address because CREATE2 bumped TCREATE's nonce 1 -> 2).
    - Tx 2: Re-TCREATE at the same address; repeated CREATE2 collides per
      EIP-684 (returns 0) while still incrementing nonce 1 -> 2 so a second
      CREATE with fresh initcode collides at nonce 2, and a third succeeds at
      nonce 3.
    """
    c2_salt = 0x12721
    child_c2_runtime = Op.PUSH1(0xC2) + Op.STOP
    child_c2_init = Initcode(deploy_code=child_c2_runtime)
    child_c1_runtime = Op.PUSH1(0xC1) + Op.STOP
    child_c1_init = Initcode(deploy_code=child_c1_runtime)

    # TCREATE runtime dispatched by calldata selector:
    # - 0: CREATE2(c2_salt, child_c2_init) -> return address
    # - 1: CREATE(child_c1_init) -> return address
    t_runtime = Conditional(
        condition=Op.EQ(Op.CALLDATALOAD(0), 0),
        if_true=(
            Om.MSTORE(child_c2_init, 64)
            + Op.MSTORE(
                0,
                Op.CREATE2(
                    value=0,
                    offset=64,
                    size=len(child_c2_init),
                    salt=c2_salt,
                ),
            )
        ),
        if_false=(
            Om.MSTORE(child_c1_init, 64)
            + Op.MSTORE(
                0, Op.CREATE(value=0, offset=64, size=len(child_c1_init))
            )
        ),
    ) + Op.RETURN(0, 32)
    t_init = Initcode(deploy_code=t_runtime)

    def _call_t(selector: int, slot: int, gas: int = 500_000) -> Bytecode:
        return (
            Op.MSTORE(0, selector)
            + Op.MSTORE(32, 0)
            + Op.POP(
                Op.CALL(
                    gas=gas,
                    address=Op.MLOAD(128),
                    args_offset=0,
                    args_size=32,
                    ret_offset=32,
                    ret_size=32,
                )
            )
            + Op.SSTORE(slot, Op.MLOAD(32))
        )

    # Factory: TCREATE then invoke separate sub-calls (so a colliding CREATE*
    # burning 63/64 of its sub-call gas does not starve subsequent checks).
    # - tx1 (calldata==0): CREATE2 (nonce 1->2), then CREATE (nonce 2->3)
    # - tx2 (calldata==1): CREATE2 (collides, nonce 1->2), CREATE (collides at
    #   nonce 2, nonce 2->3), CREATE (succeeds at nonce 3)
    factory_code = (
        Om.MSTORE(t_init, 256)
        + Op.MSTORE(
            128,
            Op.TCREATE(value=0, offset=256, size=len(t_init), salt=SALT),
        )
        + Conditional(
            condition=Op.EQ(Op.CALLDATALOAD(0), 0),
            if_true=_call_t(0, 10) + _call_t(1, 11),
            if_false=_call_t(0, 20) + _call_t(1, 21) + _call_t(1, 22),
        )
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code)
    tcreated = compute_tcreate_address(factory, SALT, t_init)
    c2_child = compute_create2_address(tcreated, c2_salt, child_c2_init)
    nonce2_child = compute_create_address(
        address=tcreated, nonce=2, opcode=Op.CREATE
    )
    nonce3_child = compute_create_address(
        address=tcreated, nonce=3, opcode=Op.CREATE
    )

    sender = pre.fund_eoa()
    tx1 = Transaction(
        sender=sender,
        to=factory,
        data=b"\x00" * 32,
        nonce=0,
        gas_limit=3_000_000,
    )
    tx2 = Transaction(
        sender=sender,
        to=factory,
        data=(1).to_bytes(32, "big"),
        nonce=1,
        gas_limit=3_000_000,
    )

    blockchain_test(
        pre=pre,
        blocks=[Block(txs=[tx1, tx2])],
        post={
            factory: Account(
                storage={
                    10: c2_child,
                    11: nonce2_child,
                    20: 0,  # CREATE2 collision on tx2
                    21: 0,  # CREATE at nonce 2 collides (CREATE2 bumped nonce)
                    22: nonce3_child,  # CREATE at nonce 3 succeeds
                }
            ),
            tcreated: Account.NONEXISTENT,
            c2_child: Account(nonce=1, code=child_c2_runtime),
            nonce2_child: Account(nonce=1, code=child_c1_runtime),
            nonce3_child: Account(nonce=1, code=child_c1_runtime),
        },
    )


def test_create_collision_inside_tcreate_increments_nonce(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
) -> None:
    """
    Tx 1: TCREATE deploys persistent child at nonce 1.
    Tx 2: Re-TCREATE at same address; first CREATE collides (returns 0 and
    increments nonce 1 -> 2), second CREATE succeeds at nonce 2.
    """
    child_runtime = Op.PUSH1(0xAA) + Op.STOP
    child_init = Initcode(deploy_code=child_runtime)
    t_runtime = (
        Om.MSTORE(child_init, 64)
        + Op.MSTORE(0, Op.CREATE(value=0, offset=64, size=len(child_init)))
        + Op.RETURN(0, 32)
    )
    t_init = Initcode(deploy_code=t_runtime)

    def _call_create(slot: int, gas: int = 500_000) -> Bytecode:
        return (
            Op.MSTORE(32, 0)
            + Op.POP(
                Op.CALL(
                    gas=gas,
                    address=Op.MLOAD(128),
                    ret_offset=32,
                    ret_size=32,
                )
            )
            + Op.SSTORE(slot, Op.MLOAD(32))
        )

    factory_code = (
        Om.MSTORE(t_init, 256)
        + Op.MSTORE(
            128, Op.TCREATE(value=0, offset=256, size=len(t_init), salt=SALT)
        )
        + Conditional(
            condition=Op.EQ(Op.CALLDATALOAD(0), 0),
            if_true=_call_create(1),
            if_false=_call_create(2) + _call_create(3),
        )
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code)
    tcreated = compute_tcreate_address(factory, SALT, t_init)
    child1 = compute_create_address(
        address=tcreated, nonce=1, opcode=Op.CREATE
    )
    child2 = compute_create_address(
        address=tcreated, nonce=2, opcode=Op.CREATE
    )

    sender = pre.fund_eoa()
    tx1 = Transaction(
        sender=sender,
        to=factory,
        data=b"\x00" * 32,
        nonce=0,
        gas_limit=3_000_000,
    )
    tx2 = Transaction(
        sender=sender,
        to=factory,
        data=(1).to_bytes(32, "big"),
        nonce=1,
        gas_limit=3_000_000,
    )

    blockchain_test(
        pre=pre,
        blocks=[Block(txs=[tx1, tx2])],
        post={
            factory: Account(storage={1: child1, 2: 0, 3: child2}),
            tcreated: Account.NONEXISTENT,
            child1: Account(nonce=1, code=child_runtime),
            child2: Account(nonce=1, code=child_runtime),
        },
    )


@pytest.mark.parametrize("endowment", [0, 5])
def test_tcreate_extcodehash_full_lifecycle(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    endowment: int,
) -> None:
    """
    Verify EXTCODEHASH / EXTCODESIZE across all 3 phases of EIPs#12721:
    1. During initcode: EXTCODEHASH == EMPTY_CODE_HASH (nonce == 1), SIZE == 0.
    2. Post-initcode (same tx): EXTCODEHASH == runtime hash, SIZE == len.
    3. Next tx (post-finalization): EXTCODEHASH == 0 if endowment == 0, else
       EMPTY_CODE_HASH (account keeps balance with nonce 0 and empty code).
    """
    runtime = Op.PUSH1(0x42) + Op.STOP
    recorder = pre.deploy_contract(
        Op.SSTORE(0, Op.CALLDATALOAD(0))
        + Op.SSTORE(1, Op.CALLDATALOAD(32))
        + Op.STOP
    )
    # Initcode reports own EXTCODEHASH and EXTCODESIZE to recorder (no SSTORE
    # inside TCREATE context!).
    init_prefix = (
        Op.MSTORE(0, Op.EXTCODEHASH(Op.ADDRESS))
        + Op.MSTORE(32, Op.EXTCODESIZE(Op.ADDRESS))
        + Op.POP(Op.CALL(address=recorder, args_offset=0, args_size=64))
    )
    t_init = Initcode(deploy_code=runtime, initcode_prefix=init_prefix)
    factory_code = Conditional(
        condition=Op.EQ(Op.CALLDATALOAD(0), 0),
        if_true=(
            Om.MSTORE(t_init, 0)
            + Op.SSTORE(
                0,
                Op.TCREATE(
                    value=endowment, offset=0, size=len(t_init), salt=SALT
                ),
            )
            + Op.SSTORE(1, Op.EXTCODEHASH(Op.SLOAD(0)))
            + Op.SSTORE(2, Op.EXTCODESIZE(Op.SLOAD(0)))
        ),
        if_false=(
            Op.SSTORE(3, Op.EXTCODEHASH(Op.SLOAD(0)))
            + Op.SSTORE(4, Op.EXTCODESIZE(Op.SLOAD(0)))
        ),
    )
    factory = pre.deploy_contract(code=factory_code, balance=endowment + 10)
    tcreated = compute_tcreate_address(factory, SALT, t_init)
    sender = pre.fund_eoa()

    tx1 = Transaction(
        sender=sender,
        to=factory,
        data=b"\x00" * 32,
        nonce=0,
        gas_limit=3_000_000,
    )
    tx2 = Transaction(
        sender=sender,
        to=factory,
        data=(1).to_bytes(32, "big"),
        nonce=1,
        gas_limit=1_000_000,
    )

    expected_post_tx_hash = EMPTY_CODE_HASH if endowment > 0 else 0
    post: dict[Address, Account] = {
        recorder: Account(storage={0: EMPTY_CODE_HASH, 1: 0}),
        factory: Account(
            storage={
                0: tcreated,
                1: runtime.keccak256(),
                2: len(runtime),
                3: expected_post_tx_hash,
                4: 0,
            }
        ),
    }
    if endowment > 0:
        post[tcreated] = Account(balance=endowment, nonce=0, code=b"")
    else:
        post[tcreated] = Account.NONEXISTENT

    blockchain_test(pre=pre, blocks=[Block(txs=[tx1, tx2])], post=post)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("call_drain_refill", id="call-0-x-0-refill"),
        pytest.param("sendall_drain_refill", id="sendall-0-x-0-refill"),
        pytest.param("self_call_no_refill", id="self-call-no-spurious-refill"),
        pytest.param(
            "self_sendall_no_refill", id="self-sendall-no-spurious-refill"
        ),
        pytest.param("sendall_into_tcreate", id="sendall-into-0bal-tcreate"),
        pytest.param("call_gas0_stipend", id="call-gas0-stipend-succeeds"),
    ],
)
def test_tcreate_balance_state_gas_edge_cases(
    state_test: StateTestFiller,
    pre: Alloc,
    mode: str,
) -> None:
    """
    Verify all EIP-8360 / EIPs#12721 balance state-gas edge cases.

    - 0 -> x -> 0 refill via CALL and SENDALL (reclaims NEW_ACCOUNT state gas)
    - Self-CALL and self-SENDALL leave balance unchanged (no spurious refill)
    - SENDALL from an external contract into a 0-balance TCREATE account
      charges NEW_ACCOUNT state gas
    - CALL(gas=0, to=tcreate, value=1) charges NEW_ACCOUNT in the caller frame
      so it succeeds instead of OOGing inside the 2,300-gas child stipend
    """
    sink = pre.fund_eoa(amount=1)
    sender = pre.fund_eoa()

    if mode in ("call_drain_refill", "sendall_drain_refill"):
        drain_op = (
            Op.POP(Op.CALL(address=sink, value=Op.SELFBALANCE)) + Op.STOP
            if mode == "call_drain_refill"
            else Op.SELFDESTRUCT(sink)
        )
        t_init = Initcode(deploy_code=drain_op)
        # Tight gas budget (320,000): easily covers one NEW_ACCOUNT (183,600)
        # plus execution (~70k) when the first 0 -> 1 -> 0 drain refills
        # NEW_ACCOUNT; without the refill, two NEW_ACCOUNT charges (367,200)
        # cannot fit in 320,000 gas.
        factory_code = (
            Om.MSTORE(t_init, 0)
            + Op.MSTORE(
                128, Op.TCREATE(value=1, offset=0, size=len(t_init), salt=1)
            )
            + Op.POP(Op.CALL(address=Op.MLOAD(128)))
            + Op.MSTORE(
                160, Op.TCREATE(value=1, offset=0, size=len(t_init), salt=2)
            )
            + Op.POP(Op.CALL(address=Op.MLOAD(160)))
            + Op.STOP
        )
        factory = pre.deploy_contract(code=factory_code, balance=10)
        t1 = compute_tcreate_address(factory, 1, t_init)
        t2 = compute_tcreate_address(factory, 2, t_init)
        state_test(
            pre=pre,
            tx=Transaction(sender=sender, to=factory, gas_limit=320_000),
            post={
                factory: Account(balance=8),
                sink: Account(balance=3),
                t1: Account.NONEXISTENT,
                t2: Account.NONEXISTENT,
            },
        )
    elif mode in ("self_call_no_refill", "self_sendall_no_refill"):
        self_op = (
            Conditional(
                condition=Op.EQ(Op.CALLDATALOAD(0), 1),
                if_true=Op.STOP,
                if_false=(
                    Op.MSTORE(0, 1)
                    + Op.POP(
                        Op.CALL(
                            address=Op.ADDRESS,
                            value=Op.SELFBALANCE,
                            args_size=32,
                        )
                    )
                    + Op.STOP
                ),
            )
            if mode == "self_call_no_refill"
            else Op.SELFDESTRUCT(Op.ADDRESS)
        )
        t_init = Initcode(deploy_code=self_op)
        # helper2 attempts a second funded TCREATE inside a child call.
        # Under a 320,000 tx gas cap: TCREATE #1 charges 183,600, then
        # self-CALL/self-SENDALL MUST NOT refill it, so helper2's TCREATE #2
        # runs out of gas cleanly while TCREATE #1 persists with balance 1.
        helper2_code = (
            Om.MSTORE(t_init, 0)
            + Op.POP(Op.TCREATE(value=1, offset=0, size=len(t_init), salt=2))
            + Op.STOP
        )
        helper2 = pre.deploy_contract(code=helper2_code, balance=10)
        factory_code = (
            Om.MSTORE(t_init, 0)
            + Op.MSTORE(
                128, Op.TCREATE(value=1, offset=0, size=len(t_init), salt=1)
            )
            + Op.POP(Op.CALL(address=Op.MLOAD(128)))
            + Op.POP(Op.CALL(address=helper2))
            + Op.STOP
        )
        factory = pre.deploy_contract(code=factory_code, balance=10)
        t1 = compute_tcreate_address(factory, 1, t_init)
        t2 = compute_tcreate_address(helper2, 2, t_init)
        state_test(
            pre=pre,
            tx=Transaction(sender=sender, to=factory, gas_limit=320_000),
            post={
                factory: Account(balance=9),
                helper2: Account(balance=10),
                t1: Account(balance=1, nonce=0, code=b""),
                t2: Account.NONEXISTENT,
            },
        )
    elif mode == "sendall_into_tcreate":
        t_init = Initcode(deploy_code=Op.STOP)
        sweeper = pre.deploy_contract(
            code=Op.SELFDESTRUCT(Op.CALLDATALOAD(0)), balance=5
        )
        # Create 0-balance TCREATE (0 state gas), then trigger sweeper's
        # SENDALL(tcreated) with only 100k gas -> MUST OOG because sweeping
        # into a 0-balance TCREATE charges 183,600 NEW_ACCOUNT state gas!
        # Then retry with 300k gas -> MUST succeed!
        factory_code = (
            Om.MSTORE(t_init, 0)
            + Op.MSTORE(
                128, Op.TCREATE(value=0, offset=0, size=len(t_init), salt=SALT)
            )
            + Op.MSTORE(0, Op.MLOAD(128))
            + Op.SSTORE(0, Op.CALL(gas=100_000, address=sweeper, args_size=32))
            + Op.SSTORE(1, Op.CALL(gas=300_000, address=sweeper, args_size=32))
            + Op.STOP
        )
        factory = pre.deploy_contract(code=factory_code)
        tcreated = compute_tcreate_address(factory, SALT, t_init)
        state_test(
            pre=pre,
            tx=Transaction(sender=sender, to=factory, gas_limit=1_000_000),
            post={
                factory: Account(storage={0: 0, 1: 1}),
                tcreated: Account(balance=5, nonce=0, code=b""),
                sweeper: Account(balance=0),
            },
        )
    else:
        assert mode == "call_gas0_stipend"
        t_init = Initcode(deploy_code=Op.STOP)
        # Create 0-balance TCREATE, then CALL(gas=0, to=tcreated, value=1).
        # Caller has plenty of execution gas, while child only gets the 2,300
        # gas stipend -> succeeds because NEW_ACCOUNT is charged in caller!
        factory_code = (
            Om.MSTORE(t_init, 0)
            + Op.MSTORE(
                128, Op.TCREATE(value=0, offset=0, size=len(t_init), salt=SALT)
            )
            + Op.SSTORE(0, Op.CALL(gas=0, address=Op.MLOAD(128), value=1))
            + Op.STOP
        )
        factory = pre.deploy_contract(code=factory_code, balance=10)
        tcreated = compute_tcreate_address(factory, SALT, t_init)
        state_test(
            pre=pre,
            tx=Transaction(sender=sender, to=factory, gas_limit=1_000_000),
            post={
                factory: Account(storage={0: 1}, balance=9),
                tcreated: Account(balance=1, nonce=0, code=b""),
            },
        )


@pytest.mark.parametrize(
    "drain_via_sendall",
    [
        pytest.param(False, id="frame-tx-call-drain"),
        pytest.param(True, id="frame-tx-sendall-drain"),
    ],
)
def test_tcreate_frame_tx_cross_frame_balance_refill(
    state_test: StateTestFiller,
    pre: Alloc,
    drain_via_sendall: bool,
) -> None:
    """
    Verify Type-6 FrameTransaction support for TCREATE balance refills.

    - Frame 0 (VERIFY): sender approves.
    - Frame 1 (SENDER): sender TCREATEs and funds T with value=1 (charging
      NEW_ACCOUNT state gas to Frame 1's state pool).
    - Frame 2 (SENDER): sender calls T which drains its balance to sink via
      CALL or SENDALL, refilling Frame 1's state gas receipt cleanly without
      hitting `assert gas_meter.reservoir is not None`.
    """
    sink = pre.fund_eoa(amount=1)
    drain_runtime = (
        Op.SELFDESTRUCT(sink)
        if drain_via_sendall
        else Op.POP(Op.CALL(address=sink, value=Op.SELFBALANCE)) + Op.STOP
    )
    t_init = Initcode(deploy_code=drain_runtime)

    sender_code = Conditional(
        condition=Op.ISZERO(Op.TXPARAM(Spec8141.TXPARAM_CURRENT_FRAME_INDEX)),
        if_true=APPROVE_ALL,
        if_false=Conditional(
            condition=Op.EQ(
                Op.TXPARAM(Spec8141.TXPARAM_CURRENT_FRAME_INDEX), 1
            ),
            if_true=(
                Om.MSTORE(t_init, 0)
                + Op.SSTORE(
                    0,
                    Op.TCREATE(value=1, offset=0, size=len(t_init), salt=SALT),
                )
                + Op.STOP
            ),
            if_false=(Op.SSTORE(1, Op.CALL(address=Op.SLOAD(0))) + Op.STOP),
        ),
    )
    sender = pre.deploy_contract(code=sender_code, balance=10**18)
    tcreated = compute_tcreate_address(sender, SALT, t_init)

    tx = Transaction(
        ty=Spec8141.FRAME_TX_TYPE,
        sender=sender,
        nonce=1,
        frames=[
            Frame(
                mode=Spec8141.MODE_VERIFY,
                flags=Spec8141.APPROVE_EXECUTION_AND_PAYMENT,
                gas_limit=100_000,
                state_gas_limit=0,
            ),
            Frame(
                mode=Spec8141.MODE_SENDER,
                gas_limit=500_000,
                state_gas_limit=500_000,
            ),
            Frame(
                mode=Spec8141.MODE_SENDER,
                gas_limit=500_000,
                state_gas_limit=500_000,
            ),
        ],
    )

    state_test(
        pre=pre,
        post={
            sender: Account(storage={0: tcreated, 1: 1}),
            sink: Account(balance=2),
            tcreated: Account.NONEXISTENT,
        },
        tx=tx,
    )
